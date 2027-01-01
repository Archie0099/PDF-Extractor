"""Starts the app with a double-click on ``Start PDF Extractor.bat``.

Runs the server in the background and opens the page in the browser. The small window
keeps the server running: closing it stops the app.
"""

import os
import socket
import subprocess
import threading
import time
import urllib.request

import uvicorn

APP = "app:app"
TITLE = "PDF Extractor"

# Set if the server could not start, so that nobody waits for it in vain.
_server_failed = threading.Event()


def _free_port(preferred: int = 8000) -> int:
    """``preferred`` if nothing else uses it, or any other free port."""
    for candidate in (preferred, 0):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("127.0.0.1", candidate))
            return s.getsockname()[1]
        except OSError:
            continue
        finally:
            s.close()
    return preferred


def _serve(port: int) -> None:
    """The server, in a thread of its own. Only the main thread may handle signals, so that
    part of uvicorn is switched off."""
    config = uvicorn.Config(APP, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None
    try:
        server.run()
    except Exception as exc:  # such as a port that was just taken
        print(f"Server thread failed: {exc}")
        _server_failed.set()


def _wait_until_up(url: str, timeout: float = 180.0) -> bool:
    """Wait until the server answers, which it does once the models are loaded."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _server_failed.is_set():
            return False  # it did not start
        try:
            urllib.request.urlopen(url, timeout=1)
            return True
        except Exception:
            time.sleep(0.4)
    return False


def _find_chrome() -> str | None:
    """Where Chrome is, or else Edge, or None."""
    pf = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    pf86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    local = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        os.path.join(pf, "Google", "Chrome", "Application", "chrome.exe"),
        os.path.join(pf86, "Google", "Chrome", "Application", "chrome.exe"),
        os.path.join(local, "Google", "Chrome", "Application", "chrome.exe"),
        os.path.join(pf86, "Microsoft", "Edge", "Application", "msedge.exe"),
        os.path.join(pf, "Microsoft", "Edge", "Application", "msedge.exe"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _open_in_browser(url: str) -> None:
    """Open the page in Chrome or Edge, or else in the default browser."""
    chrome = _find_chrome()
    if chrome:
        try:
            subprocess.Popen([chrome, "--new-window", url])
            return
        except Exception:
            pass
    import webbrowser
    webbrowser.open(url)


def main() -> None:
    port = _free_port(8000)
    url = f"http://127.0.0.1:{port}/"

    threading.Thread(target=_serve, args=(port,), daemon=True).start()
    print(f"Starting {TITLE} on {url} (loading the models, the first time takes longer)...")

    if not _wait_until_up(url):
        print("The server did not start in time. Check the messages above.")
        input("Press Enter to close...")
        return

    _open_in_browser(url)

    bar = "=" * 60
    print("\n" + bar)
    print(f"  {TITLE} is running. It opened in your browser.")
    print("  KEEP THIS WINDOW OPEN while you use the app.")
    print("  Close this window (or press Ctrl+C) to stop the app.")
    print(bar + "\n")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
