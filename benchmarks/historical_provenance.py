"""Verify retained evidence against immutable Git objects, not a mutable checkout."""
from contextlib import contextmanager
import hashlib
import io
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile


def git_bytes(root, *args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], stderr=subprocess.PIPE
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(
            "historical Git object unavailable; use a full checkout containing the pinned commit"
        ) from exc


def validate_commit(root, commit, tree):
    if not all(re.fullmatch(r"[a-f0-9]{40}", value) for value in (commit, tree)):
        raise ValueError("invalid pinned Git identity")
    actual_commit = git_bytes(root, "rev-parse", "--verify", commit + "^{commit}").decode().strip()
    actual_tree = git_bytes(root, "rev-parse", "--verify", commit + "^{tree}").decode().strip()
    if (actual_commit, actual_tree) != (commit, tree):
        raise ValueError("pinned historical Git commit/tree mismatch")


def verify_historical_sources(root, commit, tree, hashes):
    validate_commit(root, commit, tree)
    for path, digest in hashes.items():
        historical = git_bytes(root, "show", commit + ":" + path)
        if hashlib.sha256(historical).hexdigest() != digest:
            raise ValueError(f"historical source SHA-256 mismatch: {path}")


def verify_historical_receipt(root, commit, path):
    if (root / path).read_bytes() != git_bytes(root, "show", commit + ":" + path):
        raise ValueError(f"historical receipt differs from pinned commit: {path}")


@contextmanager
def historical_snapshot(root, commit, tree, paths):
    """Extract only pinned regular files/dirs into a fresh private directory."""
    validate_commit(root, commit, tree)
    archive = git_bytes(root, "archive", "--format=tar", commit, "--", *paths)
    with tempfile.TemporaryDirectory(prefix="gtc-historical-") as tmp:
        target = Path(tmp)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            for member in tar:
                dest = target / member.name
                if Path(member.name).is_absolute() or ".." in Path(member.name).parts:
                    raise ValueError("invalid historical archive path")
                if member.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as source:
                        dest.write_bytes(source.read())
                else:
                    raise ValueError("unexpected historical archive member")
        yield target
