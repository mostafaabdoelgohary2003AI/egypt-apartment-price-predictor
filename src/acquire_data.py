"""
Download the raw listings snapshot used in this project.

Source: Hugging Face dataset `elsiddik/egypt-real-estate-prices-compounds-2026`
(v2.0, snapshot 2026-12-25), file `data/egypt_real_estate_listings_sale.csv`.
The snapshot was produced by scraping PropertyFinder Egypt and Nawy public
listing pages (no login). Licence on the dataset card: CC BY 4.0.

Run:  python src/acquire_data.py
"""
import hashlib
import json
import pathlib
import urllib.request

BASE = "https://huggingface.co/datasets/elsiddik/egypt-real-estate-prices-compounds-2026/resolve/main"
FILES = ["data/egypt_real_estate_listings_sale.csv", "data/quality_report.json"]
OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name in FILES:
        dest = OUT / pathlib.Path(name).name
        urllib.request.urlretrieve(f"{BASE}/{name}", dest)
        raw = dest.read_bytes()
        meta[dest.name] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "source_url": f"{BASE}/{name}",
        }
        print(f"{dest.name}: {len(raw):,} bytes  sha256={meta[dest.name]['sha256'][:16]}...")
    (OUT / "download_manifest.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {OUT/'download_manifest.json'}")


if __name__ == "__main__":
    main()
