#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Swap DV01 MVP - one-command start for macOS / Linux.
#
#   ./run.sh               set up (first time only) and start the app
#   ./run.sh --setup-only  set up the Python environment, then exit
#   ./run.sh --share       start it for other computers on this network too
#                          (asks them for an access code; see README.md)
#
# What it does:
#   1. finds Python 3.12 or newer;
#   2. creates a private virtual environment in ./.venv if it is missing;
#   3. installs/updates the pinned packages from requirements.txt (only when
#      that file has changed since the last install);
#   4. starts the app on http://localhost:8501 (this computer only), or with
#      --share on every network address of this computer, behind an access code.
#
# Optional environment variables:
#   MVP_VENV_DIR  where to put the virtual environment (default: ./.venv)
#   MVP_PYTHON    a specific Python interpreter to use (e.g. python3.12)
#   MVP_PORT      port to serve on (default: 8501)
#   APP_ACCESS_CODE  the code other people type in when sharing (default: a new
#                    random code each start, printed below)
# -----------------------------------------------------------------------------
set -euo pipefail

# Always work from the folder this script lives in.
MVP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$MVP_DIR"

VENV_DIR="${MVP_VENV_DIR:-$MVP_DIR/.venv}"
PORT="${MVP_PORT:-8501}"
SETUP_ONLY=0
SHARE=0
for arg in "$@"; do
    case "$arg" in
        --setup-only) SETUP_ONLY=1 ;;
        --share)      SHARE=1 ;;
        *) printf 'Unknown option: %s  (use --setup-only or --share)\n' "$arg" >&2; exit 2 ;;
    esac
done

say()  { printf '\n==> %s\n' "$*"; }
fail() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

# --- 1. Find a suitable Python (3.12+) ---------------------------------------
is_ok_python() {
    "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1
}

PYTHON=""
if [[ -n "${MVP_PYTHON:-}" ]]; then
    is_ok_python "$MVP_PYTHON" || fail "MVP_PYTHON=$MVP_PYTHON is not Python 3.12 or newer."
    PYTHON="$MVP_PYTHON"
else
    for candidate in python3.13 python3.12 python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 && is_ok_python "$candidate"; then
            PYTHON="$candidate"; break
        fi
    done
fi
[[ -n "$PYTHON" ]] || fail "Python 3.12 or newer was not found.
Install it from https://www.python.org/downloads/ and run this script again
(or use Docker instead - see README.md)."

# --- 2. Create the virtual environment if missing ----------------------------
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    say "Creating a private Python environment in $VENV_DIR (first run only)"
    "$PYTHON" -m venv "$VENV_DIR" || fail "Could not create the virtual environment.
On Debian/Ubuntu you may need:  sudo apt install python3-venv"
fi
VPY="$VENV_DIR/bin/python"

# --- 3. Install packages when requirements.txt has changed -------------------
STAMP="$VENV_DIR/.requirements.installed"
if [[ ! -f "$STAMP" ]] || ! cmp -s requirements.txt "$STAMP"; then
    say "Installing packages (first run takes a few minutes)"
    "$VPY" -m pip install --disable-pip-version-check --upgrade pip
    "$VPY" -m pip install --disable-pip-version-check -r requirements.txt
    cp requirements.txt "$STAMP"
else
    say "Packages already installed"
fi

if [[ "$SETUP_ONLY" == 1 ]]; then
    say "Setup complete ($("$VPY" --version)). Start the app with ./run.sh"
    exit 0
fi

# --- 4. Start the app --------------------------------------------------------
[[ -f web/server.py ]] || fail "web/server.py not found - is this the complete mvp folder?"

URL="http://localhost:$PORT"
say "Starting the app at $URL  (press Ctrl+C to stop)"

# Open the browser once the app answers its health check (gives up after 60 s).
(
    for _ in $(seq 1 60); do
        if "$VPY" -c "import urllib.request; urllib.request.urlopen('$URL/healthz', timeout=1)" >/dev/null 2>&1; then
            if command -v open >/dev/null 2>&1; then open "$URL"
            elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL" >/dev/null 2>&1
            fi
            exit 0
        fi
        sleep 1
    done
) &

if [[ "$SHARE" == 0 ]]; then
    # --host 127.0.0.1: only this computer can reach the app.
    exec "$VPY" -m uvicorn web.server:app --host 127.0.0.1 --port "$PORT"
fi

# --- Sharing: every network address, behind an access code ----------------
if [[ -z "${APP_ACCESS_CODE:-}" ]]; then
    # 8 letters/digits without look-alikes (0/O, 1/l/I), shown as xxxx-xxxx
    APP_ACCESS_CODE="$("$VPY" -c 'import secrets; a="abcdefghjkmnpqrstuvwxyz23456789"; c="".join(secrets.choice(a) for _ in range(8)); print(c[:4]+"-"+c[4:])')"
fi
export APP_ACCESS_CODE

ADDRS=""
if command -v ipconfig >/dev/null 2>&1; then                 # macOS
    for ifc in en0 en1 en2; do
        ip="$(ipconfig getifaddr "$ifc" 2>/dev/null || true)"; [[ -n "$ip" ]] && ADDRS="$ADDRS $ip"
    done
elif command -v hostname >/dev/null 2>&1; then               # Linux
    ADDRS="$(hostname -I 2>/dev/null || true)"
fi

say "Sharing on this network. Send people this link and code:"
for ip in $ADDRS; do printf '      http://%s:%s\n' "$ip" "$PORT"; done
[[ -z "${ADDRS// }" ]] && printf '      http://<this computer'"'"'s IP address>:%s\n' "$PORT"
printf '      access code: %s   (any user name)\n' "$APP_ACCESS_CODE"
printf '   The app stops when this window is closed or this computer sleeps.\n'
printf '   On a Mac, click Allow if asked to accept incoming network connections.\n'

# keep a Mac awake (not the display) while it is serving
if command -v caffeinate >/dev/null 2>&1; then
    exec caffeinate -i "$VPY" -m uvicorn web.server:app --host 0.0.0.0 --port "$PORT"
fi
exec "$VPY" -m uvicorn web.server:app --host 0.0.0.0 --port "$PORT"
