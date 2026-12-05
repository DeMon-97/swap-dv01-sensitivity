"""
Copied unchanged from v2_jax/engine_v2.py (validated against v1 in compare_v1_v2.py).
v2_jax/ is the frozen research version; product changes go here.
"""
"""
engine_v2.py - v2 maths in JAX (NO QuantLib): curves, bootstrap, pricing, AAD.

Curve model (same as v1's PiecewiseLinearZero): continuously-compounded zero rates z_i at
the pillar times t_i, linear in t between pillars, z(t) = z_1 for t < t_1, flat-forward
extrapolation beyond the last pillar; DF(t) = exp(-z(t) t).

Bootstrap: for each curve, the vector of zero rates z solves F(z, q, parents) = 0 with
F_k = implied_quote_k(z, parents) - q_k. Forward pass: Newton's method on the whole
(lower-triangular) system. Backward pass: implicit-function theorem via jax.custom_vjp,

        dz/dq = -(dF/dz)^-1 dF/dq ,   dz/dparent = -(dF/dz)^-1 dF/dparent

so reverse-mode AD never differentiates through solver iterations (the source of v1's
solver-tolerance artefact); the derivative is exact at the converged solution.

AAD: NPV(q) is one jitted JAX function of all 127 quotes. jax.jacrev gives every trade's
sensitivity to every quote with one reverse sweep per output (batched with vmap).
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

BP = 1e-4
NEWTON_MAX = 20        # Newton iterations cap (typically converges in 3-5)
NEWTON_TOL = 1e-13     # stop when the Newton step max |dz| <= this. Newton converges
                       # quadratically to a rounding floor of ~2.5e-14 in z (measured), so a
                       # tighter test would never fire; 1e-13 stops one step after the floor.


def zero_rate(T, z, t):
    """Linear-in-t zero curve on nodes T (T[0]=0, value z[0]) with QuantLib's flat-forward
    extrapolation beyond T[-1]. z: pillar zero rates (len(T)-1)."""
    Z = jnp.concatenate([z[:1], z])
    tN = T[-1]
    zin = jnp.interp(t, T, Z)
    slope = (Z[-1] - Z[-2]) / (T[-1] - T[-2])
    fwd = Z[-1] + tN * slope
    tsafe = jnp.where(t > tN, t, 2 * tN)
    zex = (Z[-1] * tN + fwd * (tsafe - tN)) / tsafe
    return jnp.where(t <= tN, zin, zex)


def eval_terms(arr, Ts, zs, n_groups):
    """Sum coeff * exp(-sum e z t) per (group, part). zs: list (per curve id) of z or None."""
    cid, t, e = arr["cid"], arr["t"], arr["e"]
    zt = jnp.zeros(t.shape)
    for c, z in enumerate(zs):
        if z is None:
            continue
        zt = jnp.where(cid == c, zero_rate(Ts[c], z, jnp.asarray(t)), zt)
    val = arr["coeff"] * jnp.exp(-jnp.sum(e * zt * t, axis=1))
    num = jax.ops.segment_sum(val * (arr["part"] == 0), arr["group"], n_groups)
    den = jax.ops.segment_sum(val * (arr["part"] == 1), arr["group"], n_groups)
    return num, den


class Engine:
    """Compiled v2 model for one market + book. All heavy objects are numpy constants."""

    def __init__(self, mkt, trades, trade_terms):
        self.mkt = mkt
        self.names = list(mkt.curves)
        self.cid = {n: i for i, n in enumerate(self.names)}
        ctime = {n: c.time for n, c in mkt.curves.items()}
        self.Ts = [np.array([0.0] + [c.time(d) for d in c.pillar_dates]) for c in mkt.curves.values()]
        self.keys = mkt.quote_keys()
        self.q0 = mkt.quote_values()
        # registry slice of each curve, and node -> registry permutation
        self.slices, pos = {}, 0
        for n, c in mkt.curves.items():
            self.slices[n] = (pos, pos + len(c.keys), np.array(c.order)); pos += len(c.keys)
        self.curve_arr = {n: c.terms.arrays(self.cid, ctime) for n, c in mkt.curves.items()}
        self.trades = trades
        self.trade_arr = trade_terms.arrays(self.cid, ctime)
        self.n_legs = 2 * len(trades)
        self.spot = np.array([t.spot for t in trades])
        self.solvers = {n: self._make_solver(n) for n in self.names}
        self.solvers2 = {n: self._make_solver2(n) for n in self.names}   # for gamma only
        self.residual_norms = {}
        self.node_sizes = [len(c.keys) for c in mkt.curves.values()]
        self.pv_legs = jax.jit(self._pv_legs)
        self.npv = jax.jit(self._npv)
        self.curves = jax.jit(self._curves)

    # ---- one curve: residual, Newton solve, implicit-function VJP ----
    def _make_solver(self, name):
        c = self.mkt.curves[name]
        arr, Ts, n = self.curve_arr[name], self.Ts, len(c.keys)
        me, par = self.cid[name], [self.cid[p] for p in c.parents]

        def residual(z, qn, parents):
            zs = [None] * len(self.names)
            for pid, pz in zip(par, parents):
                zs[pid] = pz
            zs[me] = z
            num, den = eval_terms(arr, Ts, zs, n)
            return num / den - qn

        def newton(qn, parents):
            # start: zero rate = quote; stop when the step is below NEWTON_TOL or NEWTON_MAX (forward pass only -
            # the derivative comes from the implicit-function VJP below, not from these steps)
            def cond(c):
                i, _, err = c
                return (i < NEWTON_MAX) & (err > NEWTON_TOL)

            def body(c):
                i, z, _ = c
                F = residual(z, qn, parents)
                J = jax.jacfwd(residual)(z, qn, parents)
                dz = jnp.linalg.solve(J, F)
                return i + 1, z - dz, jnp.max(jnp.abs(dz))

            _, z, _ = jax.lax.while_loop(cond, body, (0, qn, jnp.inf))
            return z

        @jax.custom_vjp
        def solve(qn, parents):
            return newton(qn, parents)

        def fwd(qn, parents):
            z = newton(qn, parents)
            return z, (z, qn, parents)

        def bwd(res, g):
            z, qn, parents = res
            J = jax.jacfwd(residual)(z, qn, parents)
            lam = jnp.linalg.solve(J.T, g)
            _, vjp = jax.vjp(lambda q_, p_: residual(z, q_, p_), qn, parents)
            dq, dp = vjp(-lam)
            return dq, dp

        solve.defvjp(fwd, bwd)
        solve.residual = residual
        solve.newton = newton
        return solve

    # ---- second order (convexity): same solve, implicit-function rule in FORWARD mode ----
    def _make_solver2(self, name):
        """Same Newton solve as _make_solver, but its derivative is given as a custom_jvp:

            dz = -(dF/dz)^-1 (dF/dq dq + dF/dparents dparents)

        A custom_vjp (used for DV01) can only be differentiated once in reverse mode; a
        custom_jvp rule is itself written in JAX ops and calls the solver again for z, so
        JAX can differentiate it a second time. That gives exact second derivatives of the
        bootstrap (gamma) without ever differentiating through the Newton iterations."""
        first = self.solvers[name]
        residual, newton = first.residual, first.newton

        @jax.custom_jvp
        def solve2(qn, parents):
            return newton(qn, parents)

        @solve2.defjvp
        def solve2_jvp(primals, tangents):
            qn, parents = primals
            dq, dp = tangents
            z = solve2(qn, parents)                       # differentiable again (nested rule)
            J = jax.jacfwd(residual)(z, qn, parents)
            _, dF = jax.jvp(lambda q_, p_: residual(z, q_, p_), (qn, parents), (dq, dp))
            return z, -jnp.linalg.solve(J, dF)

        return solve2

    def _npv2(self, q):
        """Same NPV as _npv, built with the second-order-capable solvers."""
        zs = {}
        for n in self.names:
            a, b, order = self.slices[n]
            qn = q[a:b][order]
            parents = tuple(zs[p] for p in self.mkt.curves[n].parents)
            zs[n] = self.solvers2[n](qn, parents)
        num, _ = eval_terms(self.trade_arr, self.Ts, [zs[n] for n in self.names], self.n_legs)
        return num[0::2] - num[1::2] / self.spot

    def gamma_diag(self, q):
        """Bucketed gamma: d2 NPV / dq_i^2 for every trade and quote, per (1bp)^2.

        One vectorised call: for each quote i, a forward-over-forward pass along e_i gives
        the second derivative of every trade at once (vmap over the Q directions). Only the
        diagonal is computed (each quote moved on its own), matching the bucketed DV01.
        Returns (trades, quotes)."""
        def second(e):
            first = lambda q_: jax.jvp(self._npv2, (q_,), (e,))[1]
            return jax.jvp(first, (q,), (e,))[1]
        return jax.vmap(second)(jnp.eye(q.shape[0], dtype=q.dtype)).T * BP ** 2

    def _curves(self, q):
        """All curves' pillar zero rates, in build order (parents first)."""
        zs = {}
        for n in self.names:
            a, b, order = self.slices[n]
            qn = q[a:b][order]                       # node order = sorted pillar dates
            parents = tuple(zs[p] for p in self.mkt.curves[n].parents)
            zs[n] = self.solvers[n](qn, parents)
        return [zs[n] for n in self.names]

    def _pv_legs(self, q):
        zs = self._curves(q)
        num, _ = eval_terms(self.trade_arr, self.Ts, zs, self.n_legs)
        return num                                   # [R0, P0, R1, P1, ...] own ccy

    def _npv(self, q):
        pv = self._pv_legs(q)
        return pv[0::2] - pv[1::2] / self.spot

    # ---- curve-Jacobian split (mixed mode) ----
    def _z_flat(self, q):
        return jnp.concatenate(self._curves(q))

    def _npv_from_z(self, zflat):
        zs, i = [], 0
        for n in self.node_sizes:
            zs.append(zflat[i:i + n]); i += n
        num, _ = eval_terms(self.trade_arr, self.Ts, zs, self.n_legs)
        return num[0::2] - num[1::2] / self.spot

    # ---- diagnostics ----
    def max_residual(self, q=None):
        q = self.q0 if q is None else q
        zs = self.curves(jnp.asarray(q)); out = {}
        for i, n in enumerate(self.names):
            a, b, order = self.slices[n]
            parents = tuple(zs[self.cid[p]] for p in self.mkt.curves[n].parents)
            out[n] = float(jnp.max(jnp.abs(self.solvers[n].residual(zs[i], jnp.asarray(q[a:b][order]), parents))))
        return out

    def discount(self, name, dates, q=None):
        q = self.q0 if q is None else q
        zs = self.curves(jnp.asarray(q))
        c = self.mkt.curves[name]
        t = jnp.array([c.time(d) for d in dates])
        return np.asarray(jnp.exp(-zero_rate(self.Ts[self.cid[name]], zs[self.cid[name]], t) * t))


def aad_dv01(engine, q=None, legs=True):
    """Bucketed DV01 by JAX reverse mode. Returns dict of numpy arrays + timings.
    First call includes tracing/compilation (reported separately)."""
    q = jnp.asarray(engine.q0 if q is None else q)
    out = {}
    jac_npv = jax.jit(jax.jacrev(engine._npv))
    t0 = time.perf_counter(); J = jac_npv(q).block_until_ready(); out["t_first_call"] = time.perf_counter() - t0
    t0 = time.perf_counter(); J = jac_npv(q).block_until_ready(); out["t_aad"] = time.perf_counter() - t0
    out["dv01"] = np.asarray(J) * BP
    if legs:
        jac_legs = jax.jit(jax.jacrev(engine._pv_legs))
        JL = np.asarray(jac_legs(q)) * BP
        out["leg_r"], out["leg_p"] = JL[0::2], -JL[1::2]
    engine.npv(q).block_until_ready()                 # compile pricing alone, then time it
    t0 = time.perf_counter(); base = engine.npv(q).block_until_ready(); out["t_price"] = time.perf_counter() - t0
    out["base"] = np.asarray(base)
    return out


def aad_dv01_curve_jacobian(engine, q=None):
    """Same DV01 via the chain rule at the curves:
         dNPV/dq = dNPV/dz (pricing, forward mode over the curve nodes)
                   x dz/dq  (bootstrap, reverse mode = implicit-function VJPs, once per node).
    The bootstrap Jacobian is computed once for the whole book, so the per-trade cost is
    only that trade's own pricing - the restructuring recommended for v1 in the report."""
    q = jnp.asarray(engine.q0 if q is None else q)

    @jax.jit
    def dv01(q):
        Jq = jax.jacrev(engine._z_flat)(q)                     # (nodes, quotes)
        z = engine._z_flat(q)
        Jz = jax.jacfwd(engine._npv_from_z)(z)                 # (trades, nodes)
        return Jz @ Jq * BP

    t0 = time.perf_counter(); J = dv01(q).block_until_ready(); t_first = time.perf_counter() - t0
    t0 = time.perf_counter(); J = dv01(q).block_until_ready(); t_run = time.perf_counter() - t0
    return dict(dv01=np.asarray(J), t_first_call=t_first, t_aad=t_run)


def bump_dv01(engine, h=BP, q=None):
    """Central-difference bump-and-reprice on the v2 model (independent check of v2 AAD)."""
    q0 = np.asarray(engine.q0 if q is None else q, float)
    f = engine.npv
    f(jnp.asarray(q0)).block_until_ready()                # compile outside the timing
    t0 = time.perf_counter()
    cols = []
    for i in range(len(q0)):
        up = q0.copy(); up[i] += h
        dn = q0.copy(); dn[i] -= h
        cols.append((np.asarray(f(jnp.asarray(up))) - np.asarray(f(jnp.asarray(dn)))) / 2 * (BP / h))
    return dict(dv01=np.array(cols).T, t_bump=time.perf_counter() - t0, n_reprices=2 * len(q0))
