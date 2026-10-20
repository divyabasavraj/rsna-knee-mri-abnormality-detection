"""Build a manifest of every file in the competition (name + size).

Kaggle only lists 200 files per API call, so this pages through all of them
and appends to data/raw/file_manifest.csv. It is resumable: the last page
token is saved to data/raw/.manifest_token so a crash/restart continues.
"""
import csv
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "rsna-knee-abnormality-detection"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
MANIFEST = RAW / "file_manifest.csv"
TOKEN_FILE = RAW / ".manifest_token"


def main():
    api = KaggleApi()
    api.authenticate()

    token = TOKEN_FILE.read_text().strip() if TOKEN_FILE.exists() else None
    new_file = not MANIFEST.exists()
    pages = 0
    with MANIFEST.open("a", newline="") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(["name", "bytes"])
        while True:
            # Kaggle rate-limits (429) aggressively; never give up, just back off up to 2 min
            attempt = 0
            while True:
                try:
                    resp = api.competition_list_files(COMP, page_token=token, page_size=200)
                    break
                except Exception as e:  # noqa: BLE001
                    wait = min(120, 5 * 2 ** attempt)
                    print(f"error {str(e)[:60]}, waiting {wait}s", flush=True)
                    time.sleep(wait)
                    attempt += 1

            for f in resp.files:
                writer.writerow([f.name, f.total_bytes])
            fh.flush()
            pages += 1
            token = resp.next_page_token
            if pages % 20 == 0:
                print(f"{pages} pages, last file: {resp.files[-1].name[:60]}", flush=True)
            if not token:
                TOKEN_FILE.unlink(missing_ok=True)
                print("done")
                break
            TOKEN_FILE.write_text(token)


if __name__ == "__main__":
    main()
