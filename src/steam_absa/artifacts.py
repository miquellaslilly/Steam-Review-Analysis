"""Read and publish the experiment artifacts shared by pipeline stages."""

import json
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_jsonl(path: Path, *, content: bytes | None = None) -> list[dict]:
    if content is None:
        content = path.read_bytes()
    rows = []
    for line_number, line in enumerate(content.splitlines(), 1):
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
        rows.append(row)
    return rows


def read_checked(path: Path, expected_hash: str) -> list[dict]:
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"checksum mismatch: {path}")
    return read_jsonl(path, content=content)


def write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".tmp-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    write_bytes(path, b"".join(json_bytes(row) for row in rows))


@contextmanager
def publish_directory(destination: Path) -> Iterator[Path]:
    """Publish a run directory only after all of its output files are ready."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        pending = Path(temporary) / "run"
        pending.mkdir()
        yield pending
        pending.rename(destination)
