import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


@contextmanager
def atomic_output(path: Path, *, replace: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            handle.close()
            if replace:
                temporary.replace(path)
            else:
                path.hardlink_to(temporary)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)


def file_digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_manifest(path: Path, expected: dict):
    try:
        with atomic_output(path, replace=False) as handle:
            handle.write((json.dumps(expected, indent=2, sort_keys=True) + "\n").encode())
    except FileExistsError:
        with path.open() as handle:
            actual = json.load(handle)
        if actual != expected:
            raise ValueError(f"Cache settings differ from {path}. Choose a new cache directory.")


def point_digest(points: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(points, dtype="<f4").tobytes()).hexdigest()
