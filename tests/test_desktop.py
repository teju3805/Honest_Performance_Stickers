"""HPS Studio desktop shell: native-save API (with a stand-in window) and installers."""
import base64
import importlib.util
import plistlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "desktop" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeWindow:
    def __init__(self, answer):
        self.answer = answer

    def create_file_dialog(self, *a, **k):
        return self.answer


def test_save_folder_and_file(tmp_path, monkeypatch):
    d = _load("hps_desktop")
    fake = type(sys)("webview")
    fake.FileDialog = type("FD", (), {"OPEN": 10, "FOLDER": 20, "SAVE": 30})
    monkeypatch.setitem(sys.modules, "webview", fake)
    api = d.Api()
    api.window = FakeWindow((str(tmp_path),))
    png = base64.b64encode(b"\x89PNG fake").decode()
    out = Path(api.save_folder("HPS run g/1 2026-12-23", [
        {"name": "report.html", "data": "<p>hi</p>"},
        {"name": "a__sa.png", "data": png, "base64": True},
        {"name": "../escape.json", "data": "{}"}]))
    assert out.parent == tmp_path and out.name == "HPS run g_1 2026-12-23"
    assert (out / "report.html").read_text() == "<p>hi</p>"
    assert (out / "a__sa.png").read_bytes() == b"\x89PNG fake"
    assert not (tmp_path / "escape.json").exists() and (out / "_escape.json").exists()
    again = Path(api.save_folder("HPS run g/1 2026-12-23", [{"name": "x.txt", "data": "1"}]))
    assert again.name.endswith("(2)")
    api.window = FakeWindow(str(tmp_path / "one.txt"))
    assert api.save_file("one.txt", "hello") and (tmp_path / "one.txt").read_text() == "hello"
    api.window = FakeWindow(None)
    assert api.save_file("x.txt", "y") is None and api.save_folder("f", []) is None


def test_mac_bundle_and_linux_launcher(tmp_path, monkeypatch):
    inst = _load("install")
    monkeypatch.setattr(inst.Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.setattr(inst.os, "access", lambda *a: False)  # /Applications not writable -> ~/Applications
    (tmp_path / "Applications").mkdir()
    app = inst.install_mac(Path("/Users/x/HPS_Studio/.venv-hq/bin/python"))
    info = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    assert info["CFBundleName"] == "HPS Studio" and info["CFBundleIconFile"] == "icon"
    exe = (app / "Contents" / "MacOS" / "hps-studio")
    assert exe.stat().st_mode & 0o111 and "hps_desktop.py" in exe.read_text()
    assert (app / "Contents" / "Resources" / "icon.icns").stat().st_size > 1000
    entry = inst.install_linux(Path(sys.executable))
    assert "Name=HPS Studio" in entry.read_text()
