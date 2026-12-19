"""Local-only path policy for replaceable action-query data, separate from model artifacts."""
import json
import os
from functools import lru_cache
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parents[2]
SETTINGS = PROJECT / 'work' / 'local-cache.json'


@lru_cache(maxsize=None)
def action_cache(name):
    """Choose one root per namespace. Never split a run across drives on a network failure."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', name):
        raise ValueError(f'Invalid cache namespace: {name!r}')
    local = PROJECT / 'cache' / 'action_query' / name
    config = json.loads(SETTINGS.read_text('utf-8-sig')) if SETTINGS.is_file() else {}
    if name in config.get('pinned_local', []):
        return local
    base = os.environ.get('JIA_SH_CACHE_ROOT') or config.get('root')
    if not base:
        return local
    # Older experiments resolve their own bank independently. The cleanup
    # script leaves empty directories in place, so a directory alone isn't
    # evidence of a usable bank. Never redirect a half-built local bank.
    if local.is_dir() and not name.startswith('dance_'):
        mask = '*/*' if name == 'real4' else '*'
        if any(f.suffix.lower() in ('.npy', '.npz') for f in local.glob(mask)):
            return local
    root = Path(base)
    if not root.is_absolute() or not root.is_dir():
        raise OSError(f'Configured cache root unavailable: {base}. No local fallback.')
    return root / 'action_query' / name


def index_path(path):
    """Preserve project-relative indices locally and round-trip UNC paths on Windows."""
    return (path.relative_to(PROJECT) if path.is_relative_to(PROJECT) else path).as_posix()
