"""Fetch exactly nine pinned public constructor assets, without credentials.

Pins come from pilot_payload/runtime/auxiliary_hf_provenance.json. This script
never reads the previous host's cache, loads models, or uses a GPU. It verifies
every file before setting main refs for subsequent HF_HUB_OFFLINE=1 training.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path

PINS = {
    'Qwen/Qwen2.5-0.5B': {
        'revision': '060db6499f32faf8b98477b0a26969ef7d8b9987',
        'files': {
            'config.json': (681, '479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b'),
            'generation_config.json': (138, '8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8'),
            'merges.txt': (1671839, '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3'),
            'model.safetensors': (988097824, '88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342'),
            'tokenizer.json': (7031645, 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'),
            'tokenizer_config.json': (7228, 'c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9'),
            'vocab.json': (2776833, 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
        },
    },
    'timm/ViT-SO400M-14-SigLIP': {
        'revision': '9179d15177ece40964c50492136eda2f3e0c9f61',
        'files': {
            'open_clip_model.safetensors': (3509517656, '0a04a48b797e187a568335ab67e57a8958c32cee5a707a3feb6d4c97149dcd9c'),
        },
    },
    'timm/vit_large_patch14_reg4_dinov2.lvd142m': {
        'revision': 'f3c408e77602bb412aa65fb03dfa0d5f95cb3832',
        'files': {
            'model.safetensors': (1217515128, 'c893d72294d4c327e631ff92f428dbc14c4f93cb5581b6c5f9d89bb5d17def27'),
        },
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path, cache, size, expected_sha):
    path = Path(path)
    if not path.resolve().is_relative_to(cache.resolve()) or not path.is_file():
        raise ValueError('Downloaded asset is outside the selected cache')
    if path.stat().st_size != size or sha256(path) != expected_sha:
        raise ValueError('Pinned public asset size/SHA256 mismatch: ' + path.name)
    return {'path': str(path), 'bytes': size, 'sha256': expected_sha}


def fetch(cache, receipt, download):
    cache, receipt = Path(cache).resolve(), Path(receipt).resolve()
    rows = []
    for repo, pin in PINS.items():
        for filename, (size, expected_sha) in pin['files'].items():
            print(json.dumps({'status': 'fetching_public_asset', 'repo': repo,
                              'revision': pin['revision'], 'file': filename, 'bytes': size}), flush=True)
            path = download(repo_id=repo, filename=filename, revision=pin['revision'],
                            repo_type='model', cache_dir=str(cache), token=False,
                            local_files_only=False, endpoint='https://huggingface.co')
            row = verify_file(path, cache, size, expected_sha)
            rows.append(dict(repo=repo, revision=pin['revision'], filename=filename, **row))
            print(json.dumps({'status': 'sha256_verified', 'repo': repo, 'file': filename}), flush=True)
    # Constructors request their upstream default revisions. Freeze those names
    # only after the complete public allowlist has passed independent hashing.
    refs = {}
    for repo, pin in PINS.items():
        ref = cache / ('models--' + repo.replace('/', '--')) / 'refs/main'
        if ref.is_symlink() or not ref.parent.resolve().is_relative_to(cache):
            raise ValueError('Unsafe cache reference path')
        ref.parent.mkdir(parents=True, exist_ok=True)
        temporary = ref.with_name('main.pinned.tmp')
        temporary.write_text(pin['revision'])
        temporary.replace(ref)
        refs[repo] = pin['revision']
    # Confirm the library now resolves each name without a network request.
    for row in rows:
        resolved = download(repo_id=row['repo'], filename=row['filename'], revision='main',
                            repo_type='model', cache_dir=str(cache), token=False,
                            local_files_only=True, endpoint='https://huggingface.co')
        if Path(resolved).resolve() != Path(row['path']).resolve():
            raise ValueError('Offline main does not resolve to the verified pinned asset')
    result = {'schema_version': 1, 'status': 'all_public_assets_verified_and_offline_resolvable',
              'file_count': len(rows), 'total_bytes': sum(row['bytes'] for row in rows),
              'cache_dir': str(cache), 'main_refs': refs, 'files': rows,
              'credentials_used': False, 'model_loaded': False, 'evaluation_performed': False,
              'verified_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'training_environment': {'HF_HUB_CACHE': str(cache), 'HF_HUB_OFFLINE': '1',
                                       'TRANSFORMERS_OFFLINE': '1'}}
    receipt.parent.mkdir(parents=True, exist_ok=True)
    temporary = receipt.with_suffix(receipt.suffix + '.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temporary.replace(receipt)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    # These settings are established before importing the Hub client. token=False
    # on every call additionally prohibits use of a saved/implicit credential.
    os.environ.update(HF_HUB_OFFLINE='0', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
                      HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DOWNLOAD_TIMEOUT='120')
    from huggingface_hub import hf_hub_download
    result = fetch(args.cache_dir, args.receipt, hf_hub_download)
    print(json.dumps({'status': result['status'], 'files': result['file_count'],
                      'bytes': result['total_bytes'], 'receipt': str(args.receipt.resolve())}), flush=True)


if __name__ == '__main__':
    main()
