"""Locate the repository and constrain generated files to safe destinations."""

import os
from pathlib import Path


def repository_root():
    """Find the checkout from the package, current directory or explicit root."""
    explicit = os.environ.get("GETE_TRANSPORT_ROOT")
    if explicit:
        candidates = [Path(explicit).resolve()]
    else:
        cwd = Path.cwd()
        candidates = [*Path(__file__).resolve().parents, cwd, *cwd.parents]
    for root in candidates:
        if (root / "data/hnemd").is_dir() and (root / "simulations/gpumd").is_dir():
            return root
    raise RuntimeError("Run from a GeTe checkout or set GETE_TRANSPORT_ROOT.")


ROOT = repository_root()
DEFAULT_OUTPUT = ROOT / "outputs"


def guard_output(path):
    """Resolve a destination without allowing writes to the checkout archives."""
    target = Path(path).resolve()
    if target.is_relative_to(ROOT) and not target.is_relative_to(DEFAULT_OUTPUT):
        raise ValueError("Use outputs/ for generated files inside the checkout.")
    return target


def output_dir(path=None):
    """Create an approved output directory."""
    destination = guard_output(path or DEFAULT_OUTPUT)
    destination.mkdir(parents=True, exist_ok=True)
    return destination
