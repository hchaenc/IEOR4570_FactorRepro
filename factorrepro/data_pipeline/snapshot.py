"""Owner: A. Build a frozen snapshot from downloaded Ken French zips (development time only).

    uv run python -m factorrepro.data_pipeline.snapshot --raw data/raw --date 2026-11-29

Writes data/snapshots/<date>/<dataset_id>.csv (month as YYYY-MM, values in percent, missing left empty)
and data/snapshots/<date>/manifest.json with source URL, zip sha256, CRSP vintage, rows and date range.
All files of one snapshot must come from the same download: Ken French revises history between
releases, so mixing vintages breaks the reference comparison.
"""

import argparse
import hashlib
import io
import json
import zipfile
from datetime import date
from pathlib import Path

from factorrepro.data_pipeline.parse_french import FrenchParseError, ParsedFile, parse_french_csv
from factorrepro.data_pipeline.sources import SOURCES, Source

REPO = Path(__file__).resolve().parents[2]


def read_zip_csv(zip_path: Path) -> str:
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise FrenchParseError(f"{zip_path.name}: expected one CSV inside, found {names}")
        return zf.read(names[0]).decode("latin-1")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_table(parsed: ParsedFile, out_csv: Path) -> None:
    df = parsed.table.copy()
    df.index = df.index.strftime("%Y-%m")
    buf = io.StringIO()
    df.to_csv(buf, index_label="month", float_format="%.4f")
    out_csv.write_text(buf.getvalue())


def build_snapshot(raw_dir: Path, out_root: Path, snapshot_date: str,
                   sources: dict[str, Source] = SOURCES) -> dict:
    out_dir = out_root / snapshot_date
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"snapshot_date": snapshot_date, "units": "percent per month", "datasets": {}}
    vintages = set()
    for ds_id, src in sources.items():
        zip_path = raw_dir / src.zip_name
        if not zip_path.exists():
            raise FileNotFoundError(f"missing {zip_path}; download it first (download.py) or place it by hand")
        parsed = parse_french_csv(read_zip_csv(zip_path), src.section)
        if src.columns:
            missing = [c for c in src.columns if c not in parsed.table.columns]
            if missing:
                raise FrenchParseError(f"{src.zip_name}: columns {missing} not found; have {list(parsed.table.columns)}")
            parsed.table = parsed.table[list(src.columns)]
        write_table(parsed, out_dir / f"{ds_id}.csv")
        t = parsed.table
        manifest["datasets"][ds_id] = {
            "file": f"{ds_id}.csv",
            "source_url": src.url,
            "zip_name": src.zip_name,
            "zip_sha256": sha256(zip_path),
            "crsp_vintage": parsed.crsp_vintage,
            "block_title": parsed.block_title,
            "columns": list(t.columns),
            "rows": int(len(t)),
            "start": str(t.index[0]),
            "end": str(t.index[-1]),
            "missing_values": int(t.isna().sum().sum()),
        }
        if parsed.crsp_vintage:
            vintages.add(parsed.crsp_vintage)
    manifest["crsp_vintages"] = sorted(vintages)
    if len(vintages) > 1:
        manifest["warning"] = "files come from different CRSP vintages; re-download all files together"
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=REPO / "data" / "raw")
    p.add_argument("--out", type=Path, default=REPO / "data" / "snapshots")
    p.add_argument("--date", default=date.today().isoformat(), help="snapshot folder name (download date)")
    a = p.parse_args()
    m = build_snapshot(a.raw, a.out, a.date)
    for ds_id, d in m["datasets"].items():
        print(f"{ds_id}: {d['rows']} rows {d['start']}..{d['end']} vintage={d['crsp_vintage']}")
    if "warning" in m:
        print("WARNING:", m["warning"])


if __name__ == "__main__":
    main()
