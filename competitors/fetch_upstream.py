"""Fetch the third-party baseline code at its pinned commit.

    python -m competitors.fetch_upstream                 # all four baselines
    python -m competitors.fetch_upstream comfe protopool
    python -m competitors.fetch_upstream --check         # only verify what is there

For every baseline this clones the repository named in
``competitors/<name>/UPSTREAM_COMMIT.txt`` into ``competitors/<name>/upstream/``
(git-ignored), checks out exactly the pinned commit, verifies the hash of the
checked-out commit, and applies ``competitors/<name>/patches/*.patch`` in name
order if that folder exists. The fetched code stays under its authors' terms;
see ``docs/competitors.md``.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from ._common.upstream import METHODS, ROOT, read_pin, upstream_dir


class FetchError(RuntimeError):
    pass


def _git(args: list[str], cwd: Path | None = None) -> str:
    """Run git and return its stdout (the tests replace this function)."""
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise FetchError(f"git {' '.join(args)} failed in {cwd or Path.cwd()}:\n{result.stderr.strip()}")
    return result.stdout.strip()


def _matches(head: str, pinned: str) -> bool:
    """Full hashes must be equal; an abbreviated pin must be a prefix of the checked-out hash."""
    head, pinned = head.strip().lower(), pinned.strip().lower()
    return bool(pinned) and (head == pinned if len(pinned) == 40 else head.startswith(pinned))


def checked_out_commit(dest: Path) -> str | None:
    if not (dest / ".git").exists():
        return None
    try:
        return _git(["rev-parse", "HEAD"], cwd=dest)
    except FetchError:
        return None


def patches_of(name: str) -> list[Path]:
    return sorted((ROOT / name / "patches").glob("*.patch"))


def fetch(name: str, dest: Path | None = None, force: bool = False) -> Path:
    """Clone one baseline at its pinned commit; returns the checkout folder."""
    pin = read_pin(name)
    dest = Path(dest) if dest is not None else upstream_dir(name)
    head = checked_out_commit(dest)
    if head is not None and _matches(head, pin["commit"]) and not force:
        print(f"{name}: already at {head}")
        return dest
    if dest.exists() and any(dest.iterdir()):
        if not force:
            raise FetchError(f"{dest} exists but is not a checkout of {pin['commit']}; "
                             "remove it or pass --force to replace it.")
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    _git(["init", "--quiet"], cwd=dest)
    _git(["remote", "add", "origin", pin["repo"]], cwd=dest)
    try:  # one commit is enough; servers allow fetching a full hash directly
        _git(["fetch", "--quiet", "--depth", "1", "origin", pin["commit"]], cwd=dest)
        _git(["checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=dest)
    except FetchError:  # abbreviated pin, or a server without fetch-by-hash: take the full history
        _git(["fetch", "--quiet", "origin"], cwd=dest)
        _git(["checkout", "--quiet", "--detach", pin["commit"]], cwd=dest)
    head = _git(["rev-parse", "HEAD"], cwd=dest)
    if not _matches(head, pin["commit"]):
        raise FetchError(f"{name}: checked out {head}, but {pin['commit']} is pinned.")
    for patch in patches_of(name):
        _git(["apply", "--whitespace=nowarn", str(patch.resolve())], cwd=dest)
        print(f"{name}: applied {patch.name}")
    print(f"{name}: {pin['repo']} @ {head} -> {dest}")
    return dest


def check(name: str, dest: Path | None = None) -> bool:
    pin = read_pin(name)
    dest = Path(dest) if dest is not None else upstream_dir(name)
    head = checked_out_commit(dest)
    ok = head is not None and _matches(head, pin["commit"])
    state = "ok" if ok else ("missing" if head is None else f"at {head}")
    print(f"{name}: {state} (pinned {pin['commit']}, {dest})")
    return ok


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m competitors.fetch_upstream", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="NAME",
                        help=f"baselines to fetch (default: all of {', '.join(METHODS)})")
    parser.add_argument("--dest", help="fetch into <DEST>/<name>/ instead of competitors/<name>/upstream/ "
                                       "(then set PROTOQPM_COMPETITORS_UPSTREAM=<DEST>)")
    parser.add_argument("--force", action="store_true", help="replace an existing folder")
    parser.add_argument("--check", action="store_true", help="verify the pinned commits, fetch nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    names = list(dict.fromkeys(args.names)) or list(METHODS)
    unknown = [name for name in names if name not in METHODS]
    if unknown:
        parser.error(f"unknown baseline(s) {unknown}; available: {list(METHODS)}")
    ok = True
    for name in names:
        dest = Path(args.dest).expanduser() / name if args.dest else None
        try:
            if args.check:
                ok &= check(name, dest)
            else:
                fetch(name, dest, force=args.force)
        except FetchError as error:
            print(f"{name}: {error}", file=sys.stderr)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
