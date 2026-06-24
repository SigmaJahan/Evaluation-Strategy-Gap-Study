#!/usr/bin/env python3
"""Create a deterministic Dynamic_Feature.zip from data/Dynamic_Feature."""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data_dir",
        type=Path,
        default=root / "data" / "Dynamic_Feature",
        help="Directory containing Dynamic_Feature CSV files",
    )
    ap.add_argument(
        "--out_zip",
        type=Path,
        default=root / "data" / "Dynamic_Feature.zip",
        help="Output zip path",
    )
    args = ap.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    out_zip = args.out_zip.expanduser().resolve()
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    files = sorted(p for p in data_dir.glob("*.csv") if p.is_file())
    if not files:
        raise RuntimeError(f"No CSV files found in {data_dir}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src in files:
            # Store under a Dynamic_Feature/ prefix so every runner parses the
            # entries consistently. run_rq1.py and run_instability.py match a
            # path-prefixed pattern, while the other runners take the basename.
            info = zipfile.ZipInfo(filename=f"Dynamic_Feature/{src.name}")
            info.date_time = (2024, 1, 1, 0, 0, 0)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, src.read_bytes())

    print(f"Wrote {out_zip} ({len(files)} CSV files)")


if __name__ == "__main__":
    main()
