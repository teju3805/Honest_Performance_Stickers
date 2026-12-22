"""
HPS Studio as a desktop app: the app in its own window (no browser, no
address bar), running the study's real solvers on this computer.

    python hps.py desktop          start it from a terminal
    python hps.py install-app      add "HPS Studio" to Applications (Mac)
                                   or the Start menu and Desktop (Windows)

The window is the operating system's own web view (WebKit on macOS,
Edge WebView2 on Windows) through pywebview. Behind it, app/server.py runs
on a private port on this computer only. Saving files uses the system's
Save and folder dialogs.
"""

from __future__ import annotations

import base64
import os
import platform
import subprocess
import sys
import threading
from pathlib import Path

os.environ.setdefault("HYBRIDQ_DISABLE_CPP_CORE", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT))
ICON_PNG = Path(__file__).resolve().parent / "icon.png"
APP_NAME = "HPS Studio"


def storage_dir() -> Path:
    """Where the window keeps the app's history between launches."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home()))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    path = base / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_name(name: str) -> str:
    keep = "".join(c if c.isalnum() or c in " ._-()" else "_" for c in str(name)).strip(" .")
    return keep[:180] or "file"


class Api:
    """Functions the page can call as window.pywebview.api.<name>(...)."""

    def __init__(self):
        self.window = None

    def info(self):
        return {"desktop": True, "platform": platform.system(), "documents": str(Path.home() / "Documents")}

    def save_file(self, name, data, is_base64=False):
        """Ask where to save one file, then write it. Returns the path, or None if cancelled."""
        import webview
        result = self.window.create_file_dialog(webview.FileDialog.SAVE, save_filename=safe_name(name),
                                                directory=str(Path.home() / "Documents"))
        if not result:
            return None
        path = Path(result if isinstance(result, str) else result[0])
        path.write_bytes(base64.b64decode(data) if is_base64 else str(data).encode("utf-8"))
        return str(path)

    def save_folder(self, folder_name, files):
        """Ask for a folder, create folder_name inside it, write files [{name, data, base64}] there."""
        import webview
        result = self.window.create_file_dialog(webview.FileDialog.FOLDER, directory=str(Path.home() / "Documents"))
        if not result:
            return None
        parent = Path(result if isinstance(result, str) else result[0])
        target = parent / safe_name(folder_name)
        n = 1
        while target.exists():
            n += 1
            target = parent / f"{safe_name(folder_name)} ({n})"
        target.mkdir(parents=True)
        for f in files:
            data = base64.b64decode(f["data"]) if f.get("base64") else str(f["data"]).encode("utf-8")
            (target / safe_name(f["name"])).write_bytes(data)
        return str(target)

    def reveal(self, path):
        """Show a saved file or folder in Finder / Explorer."""
        p = Path(path)
        if not p.exists():
            return False
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(p)] if p.is_file() else ["open", str(p)])
        elif sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(p)] if p.is_file() else ["explorer", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p.parent if p.is_file() else p)])
        return True

    def open_file(self, path):
        p = Path(path)
        if not p.exists():
            return False
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        elif sys.platform == "win32":
            os.startfile(str(p))  # noqa: S606 (Windows only)
        else:
            subprocess.Popen(["xdg-open", str(p)])
        return True


def start_server():
    from http.server import ThreadingHTTPServer
    import server  # app/server.py
    if not (server.WEB / "data" / "study.json").exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("build_data", ROOT / "app" / "build_data.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.main()
    # A fixed port keeps the page's saved history (it is stored per address);
    # another free port is used only if that one is taken.
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", 8766), server.Handler)
    except OSError:
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def _mac_branding():
    """Dock icon and menu-bar name 'HPS Studio' instead of 'Python'."""
    if sys.platform != "darwin":
        return
    try:
        from Foundation import NSBundle
        info = NSBundle.mainBundle().localizedInfoDictionary() or NSBundle.mainBundle().infoDictionary()
        if info is not None:
            info["CFBundleName"] = APP_NAME
    except Exception:
        pass


def _mac_icon():
    if sys.platform != "darwin" or not ICON_PNG.exists():
        return
    try:
        from AppKit import NSApplication, NSImage
        NSApplication.sharedApplication().setApplicationIconImage_(NSImage.alloc().initWithContentsOfFile_(str(ICON_PNG)))
    except Exception:
        pass


def main(argv=None):
    try:
        import webview
    except ImportError:
        sys.exit("The desktop window needs pywebview. Install it with:\n    pip install pywebview\n"
                 "then run this again. (Or use `python hps.py app` to open the app in your browser.)")
    _mac_branding()
    httpd = start_server()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/?desktop=1#graph"
    api = Api()
    api.window = webview.create_window(APP_NAME, url, js_api=api, width=1320, height=860,
                                       min_size=(1040, 700), background_color="#F5F5F7", text_select=True)
    webview.start(_mac_icon, private_mode=False, storage_path=str(storage_dir()),
                  icon=str(ICON_PNG) if ICON_PNG.exists() else None)
    httpd.shutdown()


if __name__ == "__main__":
    main()
