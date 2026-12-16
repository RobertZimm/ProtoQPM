"""Locating and activating the fetched third-party code.

Each baseline lives in its authors' repository. ``fetch_upstream.py`` clones it
at the commit pinned in ``competitors/<name>/UPSTREAM_COMMIT.txt`` into
``competitors/<name>/upstream/`` (git-ignored). The upstream projects are
plain script folders that import each other by bare module name (``import
model``, ``from modeling.pnp import PNP``), so their folder has to be on
``sys.path`` while they are used; :func:`use_upstream` does that and keeps two
upstreams with equal module names (ProtoPNet and ProtoPool both ship
``model.py``) from shadowing each other.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # the competitors/ folder
METHODS = ("protopnet", "protopool", "comfe", "proto_non_param")

# Optional: a folder holding one checkout per method (<root>/<name>/), used
# instead of competitors/<name>/upstream/.
ENV_ROOT = "PROTOQPM_COMPETITORS_UPSTREAM"


class UpstreamMissing(RuntimeError):
    """The third-party code of a baseline has not been fetched."""


def check_name(name: str) -> str:
    if name not in METHODS:
        raise ValueError(f"Unknown baseline {name!r}. Available: {list(METHODS)}")
    return name


def read_pin(name: str) -> dict[str, str]:
    """``key: value`` lines of ``<name>/UPSTREAM_COMMIT.txt`` (repo, commit, licence, name)."""
    pin = {}
    for line in (ROOT / check_name(name) / "UPSTREAM_COMMIT.txt").read_text().splitlines():
        key, sep, value = line.partition(":")
        if sep and value.strip():
            pin[key.strip()] = value.strip()
    missing = {"repo", "commit"} - pin.keys()
    if missing:
        raise ValueError(f"{name}/UPSTREAM_COMMIT.txt lacks {sorted(missing)}")
    return pin


def upstream_dir(name: str) -> Path:
    root = os.environ.get(ENV_ROOT)
    if root:
        return Path(root).expanduser() / check_name(name)
    return ROOT / check_name(name) / "upstream"


def has_upstream(name: str) -> bool:
    path = upstream_dir(name)
    return path.is_dir() and any(path.iterdir())


def _is_under(file: str, folders: list[Path]) -> bool:
    try:
        resolved = Path(file).resolve()
    except OSError:
        return False
    return any(folder in resolved.parents for folder in folders)


def use_upstream(name: str) -> Path:
    """Put the code of ``name`` first on ``sys.path`` and return its folder.

    Modules already imported from another baseline's folder are dropped from
    ``sys.modules`` (objects created from them stay valid), so the bare
    ``import model`` of this baseline resolves to its own file. Packages without
    an ``__init__.py`` are dropped by their folder, so that a baseline can be
    loaded again after another one was used in between.
    """
    path = upstream_dir(name)
    if not has_upstream(name):
        raise UpstreamMissing(
            f"The {read_pin(name).get('name', name)} code is not in {path}. It is not part of "
            f"this repository; fetch it with: python -m competitors.fetch_upstream {name}")
    others = [upstream_dir(n).resolve() for n in METHODS if n != name]
    modules = {mod_name: getattr(module, "__file__", None) for mod_name, module in list(sys.modules.items())}
    dropped = {mod_name for mod_name, file in modules.items() if file and _is_under(file, others)}
    roots = {mod_name.split(".")[0] for mod_name in dropped}
    for mod_name, file in modules.items():
        # a package without __init__.py has no file; it goes with the package tree it belongs to
        if mod_name in dropped or (file is None and mod_name.split(".")[0] in roots):
            del sys.modules[mod_name]
    sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() not in others]
    if str(path) in sys.path:
        sys.path.remove(str(path))
    sys.path.insert(0, str(path))
    return path


def alias_dinov2() -> None:
    """Make ``import dinov2`` resolve to the DINOv2 code vendored in ``protoqpm``.

    ProtoNonParam imports Meta's ``dinov2`` package by that name; the copy under
    ``protoqpm.upstream.dinov2`` has the same layout, so no extra install is needed.
    """
    import protoqpm.upstream.dinov2 as vendored
    sys.modules.setdefault("dinov2", vendored)
