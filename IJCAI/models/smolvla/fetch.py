"""Fetch only the published base SmolVLA and its pinned processor, without tokens."""

import hashlib
import json
import time
import urllib.request
from pathlib import Path

POLICY = ("lerobot/smolvla_base", "d5ef92b547b2bf36bdd50f18ea6ed6463cb5c5af")
VLM = ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "edf555f29eae22c41c8cb9f7c215974f1f5f6d74")
BASE = "https://huggingface.co/"
ROOT = Path("smol-transfer")


def verify(path, item):
    if not path.exists() or path.stat().st_size != item["size"]:
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(1024 * 1024):
            h.update(data)
    if "lfs" in item:
        if h.hexdigest() != item["lfs"]["oid"]:
            return None
    else:
        blob = f"blob {item['size']}\0".encode() + path.read_bytes()
        if hashlib.sha1(blob).hexdigest() != item["oid"]:
            return None
    return h.hexdigest()


def group(source, file_names, output):
    repo, rev = source
    output.mkdir(exist_ok=True, parents=True)
    with urllib.request.urlopen(BASE + f"api/models/{repo}/tree/{rev}", timeout=45) as stream:
        index = {d["path"]: d for d in json.load(stream)}
    files = {}
    for name in file_names:
        item = index[name]
        dest = output / name
        sha = verify(dest, item)
        for attempt in range(5):
            if sha:
                break
            tmp = dest.with_suffix(dest.suffix + ".partial")
            try:
                url = BASE + f"{repo}/resolve/{rev}/{name}"
                if attempt:
                    url += f"?download=true&retry={attempt}"
                print("fetch", repo, name, item["size"], "attempt", attempt + 1)
                with urllib.request.urlopen(url, timeout=140) as src, tmp.open("wb") as file:
                    while data := src.read(1024 * 1024):
                        file.write(data)
                sha = verify(tmp, item)
                if sha is None:
                    raise ValueError(f"Bad digest {name}")
                tmp.replace(dest)
            except (OSError, ValueError) as err:
                print("retry", name, type(err).__name__)
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        files[name] = sha
        print("verified", name, sha)
    return dict(model=repo, revision=rev, files=files)


def main():
    proc = [
        "config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "merges.txt",
        "vocab.json",
        "chat_template.json",
        "generation_config.json",
    ]
    manifest = dict(
        vlm=group(VLM, proc, ROOT / "vlm"),
        policy=group(POLICY, ["config.json", "train_config.json", "model.safetensors"], ROOT / "policy"),
    )
    if "libero" in (ROOT / "policy/train_config.json").read_text().lower():
        raise ValueError("Check published pretraining metadata before using this release")
    (ROOT / "weights.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("verified pinned inputs")


if __name__ == "__main__":
    main()
