"""Download public regulatory source texts into data/raw with checksum metadata.

Run: uv run python -m govgraph.ingest.download

EUR-Lex sits behind an AWS WAF that sometimes answers with a 202 JS challenge (empty or short
body). We validate the downloaded HTML and fail loudly instead of saving garbage. If the file is
already present with the pinned checksum, nothing is downloaded.
"""

from __future__ import annotations

import hashlib
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"

# filename -> (url, pinned sha256 of the retrieved document). ELI English view on EUR-Lex.
SOURCES = {
    "eu_ai_act_2024_1689_en.html": (
        "https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng",
        "7f1492f07f27bcd4bb0e75b03c4244cc6441eb306afd27d8b623d1a7509af382",
    ),
}

EXPECTED_MARKERS = ('id="art_1"', 'class="oj-ti-art"')


def fetch(url: str, attempts: int = 3) -> bytes:
    last_err = ""
    for attempt in range(attempts):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (govgraph-lab)"})
        with urllib.request.urlopen(req, timeout=60) as res:  # noqa: S310 — fixed https URL
            body = res.read()
            status = res.status
        if status == 200 and all(m in body.decode("utf-8", "replace") for m in EXPECTED_MARKERS):
            return body
        last_err = f"status={status} bytes={len(body)} (WAF challenge or unexpected content)"
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(
        f"Could not download {url}: {last_err}. Try again later or fetch it in a browser."
    )


def download(filename: str, url: str, expected_sha256: str) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / filename
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected_sha256:
        print(f"{filename}: up to date")
        return dest
    data = fetch(url)
    dest.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    print(f"{filename}: {len(data)} bytes sha256={digest}")
    if digest != expected_sha256:
        print("WARNING: upstream document changed; review it and update data/SOURCES.md")
    return dest


def main() -> None:
    for filename, (url, expected_sha256) in SOURCES.items():
        download(filename, url, expected_sha256)


if __name__ == "__main__":
    main()
