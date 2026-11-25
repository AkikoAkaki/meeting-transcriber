"""Queue files from the Explorer "转录" menu by handing them to the tray, starting it when needed.

Explorer runs ``pythonw enqueue.py <file>`` once per selected file; setup_context_menu.ps1 registers it.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import appdata
import config

_LOCAL = config.LOCAL_SERVICE
# A system proxy must not see requests to the tray; Windows proxy bypass rules skip only dotless hosts.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post(paths: list[str]) -> dict:
    url = f"http://{_LOCAL['address']}:{config.API_PORT}{_LOCAL['routes']['jobs']}"
    request = urllib.request.Request(
        url, data=json.dumps({"paths": paths}).encode("utf-8"),
        headers={"Authorization": f"Bearer {appdata.load_api_secret()}", "Content-Type": "application/json"},
        method="POST")
    with _OPENER.open(request, timeout=_LOCAL["requestTimeoutSeconds"]) as response:
        return json.loads(response.read())


def _start_tray() -> None:
    subprocess.Popen([sys.executable, str(Path(__file__).with_name("tray_app.py")), "--background"],
                     creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
                     close_fds=True)


def _alert(message: str) -> None:
    ctypes.windll.user32.MessageBoxW(None, message, "Meeting Transcriber", 0x30)


def main(argv: list[str]) -> int:
    paths = [str(Path(arg).resolve()) for arg in argv]
    if not paths:
        return 0
    started = False
    deadline = time.monotonic() + _LOCAL["startTimeoutSeconds"]
    while True:
        try:
            _post(paths)
            return 0
        except urllib.error.HTTPError as exc:
            # A tray that is still starting may not have written its secret yet.
            if exc.code != 401:
                _alert(f"Could not queue {Path(paths[0]).name}: {exc.read().decode('utf-8', 'replace')}")
                return 1
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            if not isinstance(reason, ConnectionRefusedError):
                _alert(f"Could not confirm that {Path(paths[0]).name} was queued: {reason}. "
                       "Check the task panel before trying again.")
                return 1
            if not started:
                _start_tray()
                started = True
        if time.monotonic() > deadline:
            _alert("The transcriber tray did not start within a minute. Run start.bat and try again.")
            return 1
        time.sleep(1)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
