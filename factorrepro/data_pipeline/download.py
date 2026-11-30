"""Owner: A. Download the Ken French zips listed in sources.py into data/raw/ (development time only).

    uv run python -m factorrepro.data_pipeline.download            # all sources
    uv run python -m factorrepro.data_pipeline.download --only ff_momentum_monthly

The running app never calls this. If the network blocks the site, download the zips in a browser
from the URLs this script prints and put them in data/raw/ unchanged.
"""

import argparse
import urllib.request
from pathlib import Path

from factorrepro.data_pipeline.sources import SOURCES

REPO = Path(__file__).resolve().parents[2]


def download(raw_dir: Path, only: list[str] | None = None) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for ds_id, src in SOURCES.items():
        if only and ds_id not in only:
            continue
        target = raw_dir / src.zip_name
        print(f"downloading {src.url}")
        req = urllib.request.Request(src.url, headers={"User-Agent": "factorrepro-data-pipeline"})
        with urllib.request.urlopen(req, timeout=60) as r:
            target.write_bytes(r.read())
        out.append(target)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=REPO / "data" / "raw")
    p.add_argument("--only", nargs="*", choices=sorted(SOURCES))
    a = p.parse_args()
    for path in download(a.raw, a.only):
        print(f"saved {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
