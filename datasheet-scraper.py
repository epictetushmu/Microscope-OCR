"""Compatibility CLI for the desktop app's PDF-first datasheet lookup."""

import argparse
import os
from pathlib import Path

from microscope_ocr.datasheets import lookup_datasheet


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", nargs="*", help="Reviewed component part number")
    parser.add_argument("--output", type=Path, default=Path(os.environ.get(
        "XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "microscope-ocr" / "datasheets")
    args = parser.parse_args(argv)
    part = " ".join(args.part).strip() or input("Enter the component part number: ").strip()
    try:
        result = lookup_datasheet(part, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Datasheet lookup failed: {error}\n")
    if result.path:
        print("PDF saved:", result.path)
        print("Source:", result.url)
        print("Selected Link:", result.path.resolve().as_uri())
    else:
        print(result.message)
        print("Selected Link:", result.fallback_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
