"""
Add HPS Studio to this computer's app launcher, using this project folder
and the Python environment that runs this script.

    python hps.py install-app

macOS   creates "HPS Studio.app" in /Applications (or ~/Applications)
Windows creates "HPS Studio" shortcuts in the Start menu and on the Desktop
Linux   creates a launcher entry in ~/.local/share/applications

Run it again after moving the project folder. Remove the app or shortcuts
to uninstall; nothing else on the computer is changed.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
NAME = "HPS Studio"


def check_pywebview():
    try:
        import webview  # noqa: F401
    except ImportError:
        sys.exit("pywebview is not installed in this environment. Run:\n    pip install pywebview\nthen try again.")


def install_mac(python: Path) -> Path:
    apps = Path("/Applications")
    if not os.access(apps, os.W_OK):
        apps = Path.home() / "Applications"
        apps.mkdir(exist_ok=True)
    app = apps / f"{NAME}.app"
    if app.exists():
        shutil.rmtree(app)
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "Resources").mkdir()
    shutil.copy(HERE / "icon.icns", app / "Contents" / "Resources" / "icon.icns")
    plist = {
        "CFBundleName": NAME, "CFBundleDisplayName": NAME, "CFBundleIdentifier": "in.alliance.asac-cp-076.hps-studio",
        "CFBundleVersion": "1.0", "CFBundleShortVersionString": "1.0", "CFBundlePackageType": "APPL",
        "CFBundleExecutable": "hps-studio", "CFBundleIconFile": "icon", "LSMinimumSystemVersion": "11.0",
        "NSHighResolutionCapable": True, "LSApplicationCategoryType": "public.app-category.education",
    }
    with open(app / "Contents" / "Info.plist", "wb") as f:
        plistlib.dump(plist, f)
    log = Path.home() / "Library" / "Logs" / f"{NAME}.log"
    exe = app / "Contents" / "MacOS" / "hps-studio"
    exe.write_text(f"""#!/bin/bash
# Starts HPS Studio from {ROOT}
cd "{ROOT}"
export HYBRIDQ_DISABLE_CPP_CORE=1
exec "{python}" "{ROOT / 'desktop' / 'hps_desktop.py'}" >> "{log}" 2>&1
""")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    subprocess.run(["touch", str(app)], check=False)
    lsregister = Path("/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister")
    if lsregister.exists():
        subprocess.run([str(lsregister), "-f", str(app)], check=False, capture_output=True)
    return app


def install_windows(python: Path) -> list[Path]:
    pythonw = python.with_name("pythonw.exe")
    if not pythonw.exists():
        pythonw = python
    script = ROOT / "desktop" / "hps_desktop.py"
    icon = HERE / "icon.ico"
    ps = f"""
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
$targets = @(
  (Join-Path ([Environment]::GetFolderPath('Programs')) '{NAME}.lnk'),
  (Join-Path ([Environment]::GetFolderPath('Desktop')) '{NAME}.lnk')
)
foreach ($t in $targets) {{
  $s = $shell.CreateShortcut($t)
  $s.TargetPath = '{pythonw}'
  $s.Arguments = '"{script}"'
  $s.WorkingDirectory = '{ROOT}'
  $s.IconLocation = '{icon},0'
  $s.Description = 'Honest Performance Stickers'
  $s.Save()
  Write-Output $t
}}
"""
    out = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                         capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit("Could not create the shortcuts:\n" + out.stderr)
    return [Path(line.strip()) for line in out.stdout.splitlines() if line.strip()]


def install_linux(python: Path) -> Path:
    target = Path.home() / ".local" / "share" / "applications" / "hps-studio.desktop"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"""[Desktop Entry]
Type=Application
Name={NAME}
Comment=Honest Performance Stickers
Exec=env HYBRIDQ_DISABLE_CPP_CORE=1 "{python}" "{ROOT / 'desktop' / 'hps_desktop.py'}"
Path={ROOT}
Icon={HERE / 'icon.png'}
Categories=Education;Science;
""")
    return target


def main():
    check_pywebview()
    python = Path(sys.executable)
    if sys.platform == "darwin":
        app = install_mac(python)
        print(f"Installed {app}\nOpen it from Launchpad or Applications, or press Command+Space and type HPS Studio.\n"
              "To keep it in the Dock: open it, then right-click its Dock icon > Options > Keep in Dock.")
    elif sys.platform == "win32":
        for p in install_windows(python):
            print("Created", p)
        print("Open HPS Studio from the Start menu or the Desktop shortcut.")
    else:
        print("Created", install_linux(python))


if __name__ == "__main__":
    main()
