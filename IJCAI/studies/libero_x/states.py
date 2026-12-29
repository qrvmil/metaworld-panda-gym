"""Translate the 12 trusted, git-pinned init tensors for the legacy simulator."""

import hashlib

import numpy as np

from studies.libero_x.support import (
    CODE_REVISION,
    SPECS,
    git_revision,
    load_states,
    need,
    paths,
    pinned_blob_sha,
    sha,
)


def export(source, output):
    need(git_revision(source) == CODE_REVISION, "Unexpected X source revision")
    output.mkdir(parents=True, exist_ok=True)
    for task in SPECS:
        name = paths(task)["init"]
        path = source / name
        expected = pinned_blob_sha(source, name)
        need(sha(path) == expected, "Unexpected local X init bytes")
        data = load_states(path)
        dest = output / (expected + ".npy")
        if not dest.exists():
            temp = dest.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.save(stream, data, allow_pickle=False)
            temp.replace(dest)
        reload = np.load(dest, allow_pickle=False)
        need(np.array_equal(data, reload) and data.dtype == reload.dtype, "Invalid tensor export")
        print(task[0], data.shape, hashlib.sha256(data.tobytes()).hexdigest())
