"""
access.py - optional shared access code for when the app is opened to other computers.

Turned on by setting APP_ACCESS_CODE (run.sh --share and the deploy/ setup do this).
Unset or empty = no sign-in, as before.

How it works
    * Anyone without a valid session sees a small sign-in page (/signin) asking for the
      code. A correct code sets a session cookie (HttpOnly, SameSite=Lax, 12 hours;
      also Secure when the request came in over HTTPS through the proxy).
    * The cookie holds an HMAC of a random per-process key, so a restart signs everyone
      out, and the code itself is never stored in the browser.
    * API calls without a session get 401 JSON (the page then reloads to the sign-in).
    * /healthz stays open for Docker and load balancers.
    * Wrong codes wait 1 second before answering, which makes guessing slow.

[ASSUMPTION] One code shared by the whole team; there are no individual accounts.
[ASSUMPTION] Over plain http (office network) the code crosses the network
unencrypted when typed; use the HTTPS setup in deploy/ beyond a trusted network.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import secrets
from urllib.parse import parse_qs, quote

from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse

COOKIE = "swr_session"
MAX_AGE = 12 * 3600
OPEN_PATHS = {"/healthz", "/signin"}


class AccessCode:
    """ASGI middleware around the whole app."""

    def __init__(self, app, code: str):
        self.app = app
        self.code = code.encode()
        self.key = secrets.token_bytes(32)                  # new on every start
        self.token = hmac.new(self.key, b"session:" + self.code, hashlib.sha256).hexdigest()

    # ---- helpers --------------------------------------------------------------------
    def _has_session(self, scope):
        for k, v in scope["headers"]:
            if k == b"cookie":
                for part in v.decode("latin-1").split(";"):
                    name, _, val = part.strip().partition("=")
                    if name == COOKIE and hmac.compare_digest(val, self.token):
                        return True
        return False

    @staticmethod
    def _https(scope):
        h = dict(scope["headers"])
        return scope.get("scheme") == "https" or h.get(b"x-forwarded-proto", b"") == b"https"

    @staticmethod
    def _safe_next(n):
        # only same-site relative paths, never "//host" or a full URL
        return n if n.startswith("/") and not n.startswith("//") else "/"

    # ---- ASGI -----------------------------------------------------------------------
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]
        if path == "/signin":
            return await self._signin(scope, receive, send)
        if path in OPEN_PATHS or self._has_session(scope):
            return await self.app(scope, receive, send)
        if path.startswith("/api/"):
            resp = JSONResponse(dict(ok=False, error="Your session has ended. Sign in again."),
                                status_code=401)
        else:
            nxt = path + (("?" + scope["query_string"].decode()) if scope["query_string"] else "")
            resp = RedirectResponse("/signin?next=" + quote(nxt, safe=""), status_code=303)
        await resp(scope, receive, send)

    async def _signin(self, scope, receive, send):
        qs = parse_qs(scope["query_string"].decode())
        nxt = self._safe_next(qs.get("next", ["/"])[0])
        error = ""
        if scope["method"] == "POST":
            body = b""
            while True:
                msg = await receive()
                body += msg.get("body", b"")
                if len(body) > 4096:                           # a code is a few bytes
                    break
                if not msg.get("more_body"):
                    break
            form = parse_qs(body.decode("utf-8", "replace"))
            given = form.get("code", [""])[0].strip().encode()
            nxt = self._safe_next(form.get("next", [nxt])[0])
            if given and hmac.compare_digest(given, self.code):
                resp = RedirectResponse(nxt, status_code=303)
                resp.set_cookie(COOKIE, self.token, max_age=MAX_AGE, httponly=True,
                                samesite="lax", secure=self._https(scope), path="/")
                return await resp(scope, receive, send)
            await asyncio.sleep(1.0)
            error = "That code is not right. Check it with the person who sent you the link."
        resp = HTMLResponse(_page(nxt, error), status_code=401 if error else 200,
                            headers={"Cache-Control": "no-store"})
        await resp(scope, receive, send)


def _page(nxt, error):
    err = f'<p class="err" role="alert">{html.escape(error)}</p>' if error else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign in - Swap Risk Workbench</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {{ --band:#12304a; --band-dim:#8fa6b8; --page:#f3f5f4; --ink:#17202b; --muted:#5b6670; --rule:#d5dcda;
           --neg:#b5483b; --focus:#2f7dd1; --font:"Public Sans", system-ui, -apple-system, "Segoe UI", sans-serif; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; min-height:100vh; background:var(--page); color:var(--ink);
         font:400 15px/1.5 var(--font); }}
  header {{ background:var(--band); color:#e8eef3; padding:18px 24px 0; }}
  .inner {{ max-width:1192px; margin:0 auto; }}
  .brand {{ font-weight:700; font-size:19px; letter-spacing:-0.01em; }}
  .sub {{ color:var(--band-dim); font-size:13.5px; margin-top:2px; }}
  /* the same axis as the app's tabs, with one raised tick: you are at the door */
  .axis {{ position:relative; height:34px; margin-top:16px; }}
  .axis::before {{ content:""; position:absolute; left:0; right:0; bottom:0; height:1px; background:#3d5a72; }}
  .axis::after {{ content:""; position:absolute; left:0; bottom:0; width:3px; height:100%; background:#6fd0c4; }}
  main {{ max-width:400px; margin:72px auto; padding:0 16px; }}
  h1 {{ font-size:24px; margin:0 0 6px; letter-spacing:-0.01em; }}
  p {{ color:var(--muted); margin:0 0 22px; }}
  label {{ display:block; font-weight:600; font-size:14px; margin-bottom:6px; }}
  input {{ width:100%; font:inherit; font-size:17px; padding:10px 12px; border:1px solid var(--rule);
          border-radius:4px; background:#fff; color:var(--ink); letter-spacing:0.04em; }}
  input:focus-visible, button:focus-visible {{ outline:2px solid var(--focus); outline-offset:2px; }}
  button {{ margin-top:16px; width:100%; font:600 15px var(--font); padding:11px 18px;
           border:0; border-radius:4px; background:var(--band); color:#fff; cursor:pointer; }}
  button:hover {{ background:#0b2235; }}
  @media (max-width:480px) {{ header {{ padding:16px 16px 0; }} main {{ margin-top:48px; }} }}
  .err {{ color:var(--neg); font-weight:500; margin:12px 0 0; }}
</style></head>
<body><header><div class="inner">
  <div class="brand">Swap Risk Workbench</div>
  <div class="sub">Value a swap book and see its rate risk</div>
  <div class="axis" aria-hidden="true"></div>
</div></header>
<main>
  <h1>Enter the access code</h1>
  <p>You should have received it with the link to this page.</p>
  <form method="post" action="/signin">
    <input type="hidden" name="next" value="{html.escape(nxt)}">
    <label for="code">Access code</label>
    <input id="code" name="code" type="password" autocomplete="current-password" autofocus required>
    {err}
    <button type="submit">Sign in</button>
  </form>
</main></body></html>"""
