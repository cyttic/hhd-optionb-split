#!/usr/bin/env python3
"""
Download all Hebrew texts from Ben-Yehuda Project (benyehuda.org) as plain text.
- 63,000+ works available
- Uses cursor-based pagination via the /works AJAX endpoint
- Uses one CSRF token per session (refreshed on 403)
- Saves to ./benyehuda_texts/{id}.txt
- Skips already-downloaded files (safe to stop and resume)
"""

import json
import re
import time
import requests
from bs4 import BeautifulSoup
from pathlib import Path

BASE_URL = "https://benyehuda.org"
OUTPUT_DIR = Path("benyehuda_texts")
PROGRESS_FILE = Path("benyehuda_progress.json")
PAGE_DELAY = 3.0        # seconds between page fetches
DL_DELAY = 2.0          # seconds between downloads
RATE_LIMIT_WAIT = 60    # seconds to wait on 429


def make_session():
    s = requests.Session()
    s.headers["User-Agent"] = (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(compatible; BenYehudaDownloader/1.0; +educational-use)"
    )
    return s


def get_csrf_token(session):
    soup = BeautifulSoup(session.get(f"{BASE_URL}/").text, "html.parser")
    meta = soup.find("meta", {"name": "csrf-token"})
    if meta:
        return meta["content"]
    inp = soup.find("input", {"name": "authenticity_token"})
    if inp:
        return inp["value"]
    raise RuntimeError("Could not find CSRF token")


def fetch_works_page(session, search_after_id="", search_after_value="", page=1):
    """Return (list_of_ids, next_cursor_id, next_cursor_value) for one page."""
    for attempt in range(1, 6):
        r = session.get(
            f"{BASE_URL}/works",
            params={
                "sort_by": "alphabetical_asc",
                "page": page,
                "search_after_id": search_after_id,
                "search_after_value": search_after_value,
                "reverse": "false",
            },
            headers={"X-Requested-With": "XMLHttpRequest",
                     "Accept": "text/javascript, application/javascript"},
            timeout=30,
        )
        if r.status_code == 429:
            wait = RATE_LIMIT_WAIT * attempt
            print(f"  [~] 429 on page fetch, waiting {wait}s (attempt {attempt}/5)...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        break
    else:
        raise RuntimeError(f"Page {page} failed after 5 retries due to rate limiting")

    soup = BeautifulSoup(r.text, "html.parser")
    ids = list(dict.fromkeys(
        m.group(1)
        for a in soup.find_all("a", href=True)
        if (m := re.search(r"/read/(\d+)", a["href"]))
    ))

    btn = soup.find(attrs={"data-search-after-id": True})
    if btn:
        next_id  = btn["data-search-after-id"].strip('"\\')
        next_val = btn["data-search-after-value"].strip('"\\')
    else:
        next_id, next_val = None, None

    return ids, next_id, next_val


def download_work(work_id, token, session):
    """Download a single work as plain text. Returns 'ok', 'skip', 'csrf_expired', or 'fail'."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    filepath = OUTPUT_DIR / f"{work_id}.txt"

    if filepath.exists():
        return "skip"

    for attempt in range(1, 6):
        try:
            resp = session.post(
                f"{BASE_URL}/download/{work_id}",
                data={
                    "authenticity_token": token,
                    "format": "txt",
                    "download_scope": "full",
                    "commit": "הורדה",
                },
                timeout=60,
            )
            if resp.status_code == 403:
                return "csrf_expired"
            if resp.status_code == 429:
                wait = RATE_LIMIT_WAIT * attempt
                print(f"  [~] 429 rate limit, waiting {wait}s (attempt {attempt}/5)...")
                time.sleep(wait)
                continue
            resp.raise_for_status()

            if "text" not in resp.headers.get("Content-Type", ""):
                return "fail"

            filepath.write_bytes(resp.content)
            return "ok"
        except requests.HTTPError:
            return "fail"
        except Exception as e:
            print(f"  [!] Error: {e}")
            if attempt < 5:
                time.sleep(RATE_LIMIT_WAIT)

    return "fail"


def main():
    session = make_session()
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("Fetching CSRF token...")
    token = get_csrf_token(session)
    print(f"Token: {token[:30]}...")

    stats = {"ok": 0, "skip": 0, "fail": 0}
    seen_ids = set()

    if PROGRESS_FILE.exists():
        progress = json.loads(PROGRESS_FILE.read_text())
        page       = progress["page"]
        cursor_id  = progress["cursor_id"]
        cursor_val = progress["cursor_val"]
        print(f"Resuming from page {page} (cursor id={cursor_id})")
    else:
        page = 1
        cursor_id, cursor_val = "", ""

    while True:
        print(f"\n=== Page {page} ===")
        try:
            time.sleep(PAGE_DELAY)
            ids, next_id, next_val = fetch_works_page(
                session, cursor_id, cursor_val, page
            )
        except Exception as e:
            print(f"  [!] Failed to fetch page {page}: {e}")
            break

        new_ids = [i for i in ids if i not in seen_ids]
        seen_ids.update(ids)
        print(f"  {len(new_ids)} new works (skipping {len(ids)-len(new_ids)} duplicates)")

        for work_id in new_ids:
            if (OUTPUT_DIR / f"{work_id}.txt").exists():
                stats["skip"] += 1
                continue
            time.sleep(DL_DELAY)
            status = download_work(work_id, token, session)

            if status == "csrf_expired":
                print(f"  [~] CSRF expired, refreshing token...")
                token = get_csrf_token(session)
                status = download_work(work_id, token, session)

            if status == "ok":
                size = (OUTPUT_DIR / f"{work_id}.txt").stat().st_size // 1024
                print(f"  [+] {work_id} ({size} KB)")
                stats["ok"] += 1
            elif status == "skip":
                stats["skip"] += 1
            else:
                print(f"  [-] {work_id} failed")
                stats["fail"] += 1

        # Progress every 10 pages
        if page % 10 == 0:
            print(f"\n--- Progress: downloaded={stats['ok']} "
                  f"skipped={stats['skip']} failed={stats['fail']} ---")

        # No next cursor = last page
        if not next_id:
            print("\nReached last page.")
            PROGRESS_FILE.unlink(missing_ok=True)
            break

        cursor_id, cursor_val = next_id, next_val
        page += 1
        PROGRESS_FILE.write_text(json.dumps({
            "page": page, "cursor_id": cursor_id, "cursor_val": cursor_val
        }))

    print(f"\n{'='*60}")
    print(f"Done!")
    print(f"  Downloaded : {stats['ok']}")
    print(f"  Skipped    : {stats['skip']}")
    print(f"  Failed     : {stats['fail']}")
    print(f"  Output dir : {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
