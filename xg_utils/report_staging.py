"""Stage publishable files on the destination volume with directory permissions inherited."""

from contextlib import contextmanager
from shutil import rmtree
from uuid import uuid4


@contextmanager
def staging_directory(parent):
    """Yield a workspace folder whose published files inherit the destination parent's ACL."""
    parent = parent.resolve(strict=True)
    temporary = parent / f".staging-{uuid4().hex}"
    # Python 3.13 makes TemporaryDirectory private on Windows. Renames and hard links
    # would carry that private ACL into the published results.
    temporary.mkdir()
    try:
        yield temporary
    finally:
        if temporary.resolve() != temporary:
            raise RuntimeError(f"Staging directory no longer resolves to its original path: {temporary}")
        rmtree(temporary)
