"""Install a launcher for this checkout in the current user's application menu."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
launcher = ROOT / "run.sh"
launcher.chmod(launcher.stat().st_mode | 0o111)
applications = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "applications"
applications.mkdir(parents=True, exist_ok=True)
def desktop_quote(value):
    value = str(value).replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`").replace("$", "\\$")
    return f'"{value}"'
entry = applications / "microscope-ocr.desktop"
entry.write_text("\n".join([
    "[Desktop Entry]", "Type=Application", "Name=Microscope OCR",
    "Comment=Capture, read, and document electronic component markings",
    f"Exec={desktop_quote(launcher)}", f"Icon={ROOT / 'assets' / 'icon.svg'}",
    f"Path={ROOT}", "Terminal=false", "Categories=Science;Electronics;",
    "Keywords=microscope;OCR;electronics;datasheet;", "StartupNotify=true", "",
]), encoding="utf-8")
print(f"Installed {entry}")
