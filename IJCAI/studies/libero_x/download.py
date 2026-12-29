"""Download only predeclared LIBERO-X supports. Verify Git or LFS digests upstream."""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

REVISION = "6ad3cebe79e25dea1102838633e4938608c7c1c8"
EPISODES = (0, 102, 128, 167, 206, 235, 270, 275, 293, 322, 342, 371)
BASE = "https://huggingface.co/"
DATASET = "datasets/meituan/LIBERO-X/"


def digest(path, record):
    if not path.is_file() or path.stat().st_size != record["size"]:
        return None
    content = path.read_bytes()
    sha = hashlib.sha256(content).hexdigest()
    if "lfs" in record:
        return sha if sha == record["lfs"]["oid"] else None
    blob = f"blob {len(content)}\0".encode() + content
    return sha if hashlib.sha1(blob).hexdigest() == record["oid"] else None


def fetch(root, record):
    path = root / record["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    checksum = digest(path, record)
    if checksum:
        return checksum
    url = BASE + DATASET + "resolve/" + REVISION + "/" + record["path"]
    temp = path.with_suffix(".partial")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=100) as stream, temp.open("wb") as target:
                while data := stream.read(1024 * 1024):
                    target.write(data)
            checksum = digest(temp, record)
            if not checksum:
                raise ValueError(f"Digest or size mismatch for {record['path']}")
            temp.replace(path)
            return checksum
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("x-transfer/dataset"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    source = BASE + "api/" + DATASET + "tree/" + REVISION + "/"
    metadata = {}
    for folder in ("meta", "data/chunk-000"):
        with urllib.request.urlopen(source + folder + "?limit=500", timeout=45) as f:
            metadata.update({row["path"]: row for row in json.load(f)})
    files = ["meta/" + name for name in ("info.json", "tasks.jsonl", "episodes.jsonl", "modality.json")]
    files.extend(f"data/chunk-000/episode_{i:06}.parquet" for i in (EPISODES[:1] if args.smoke else EPISODES))
    checks = {}
    for filename in files:
        checks[filename] = fetch(args.out, metadata[filename])
        print(filename, checks[filename], flush=True)
    destination = args.out / "release_manifest.json"
    if destination.exists():
        prev = json.loads(destination.read_text())
        if prev["dataset_revision"] != REVISION or any(
            prev["files"].get(name, sha) != sha for name, sha in checks.items()
        ):
            raise ValueError("Source release changed")
        checks = {**prev["files"], **checks}
    tmp = destination.with_suffix(".tmp")
    tmp.write_text(json.dumps({"dataset_revision": REVISION, "files": checks}, indent=2) + "\n")
    tmp.replace(destination)


if __name__ == "__main__":
    main()
