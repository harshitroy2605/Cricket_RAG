"""Phase 3: download every document in sources/rules_manifest.yml into data/raw/rules/.

Behaviour:
- Existing files are skipped, so it is safe to re-run.
- Each download is retried up to 3 times with increasing waits (exponential backoff).
- One failing document does not stop the others; failures are summarised at the end.
- Every file is checked to really be a PDF/DOCX (servers sometimes return an HTML
  error page with status 200) and its SHA-256 checksum is recorded.
- Manual fallback: if a site blocks scripts, save the file from your browser as
  data/raw/rules/<id>.<file_type>; the script will verify and record it.

    uv run python scripts/download_rules.py
"""

import hashlib
import json
import shutil
import sys
import time
import urllib.request

from third_umpire.config import get_settings
from third_umpire.sources import RuleDocument, enabled_documents

HEADERS = {"User-Agent": "third-umpire-rules-fetch/0.1"}
MAGIC = {"pdf": b"%PDF", "docx": b"PK"}  # first bytes of each file type (docx is a zip)
ATTEMPTS = 3
TIMEOUT_S = 30


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def has_magic(path, file_type: str) -> bool:
    with open(path, "rb") as f:
        return f.read(4).startswith(MAGIC[file_type])


def download(doc: RuleDocument, dest) -> None:
    tmp = dest.with_suffix(".part")
    for attempt in range(1, ATTEMPTS + 1):
        try:
            req = urllib.request.Request(str(doc.url), headers=HEADERS)
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f)
            if not has_magic(tmp, doc.file_type):
                raise ValueError(f"response is not a {doc.file_type} file")
            tmp.replace(dest)
            return
        except Exception as e:  # noqa: BLE001 - report any failure, then retry
            tmp.unlink(missing_ok=True)
            print(f"  attempt {attempt}/{ATTEMPTS} failed: {type(e).__name__}: {e}")
            if attempt == ATTEMPTS:
                raise
            time.sleep(2**attempt)  # 2s, 4s


def main() -> None:
    out_dir = get_settings().raw_dir / "rules"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "_downloads.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    failed: list[tuple[str, str]] = []

    docs = enabled_documents()
    for doc in docs:
        dest = out_dir / doc.filename
        if dest.exists():
            print(f"present  {doc.filename}")
            if not has_magic(dest, doc.file_type):
                failed.append((doc.id, f"existing file is not a {doc.file_type}"))
                continue
        else:
            print(f"download {doc.filename}")
            try:
                download(doc, dest)
            except Exception as e:  # noqa: BLE001
                failed.append((doc.id, f"{type(e).__name__}: {e}"))
                continue

        digest = sha256(dest)
        if doc.id in log and log[doc.id]["sha256"] != digest:
            print(f"  WARNING: {doc.id} differs from the previously recorded download")
        log[doc.id] = {"file": doc.filename, "sha256": digest, "bytes": dest.stat().st_size}
        print(f"         {dest.stat().st_size / 1e6:5.2f} MB  sha256 {digest[:12]}")

    log_path.write_text(json.dumps(log, indent=2))
    total = len(docs)
    print(f"\n{total - len(failed)}/{total} documents ready in {out_dir}")
    for doc_id, reason in failed:
        print(f"  FAILED {doc_id}: {reason}")
    if failed:
        sys.exit(1)  # non-zero exit so automation (CI) notices


if __name__ == "__main__":
    main()
