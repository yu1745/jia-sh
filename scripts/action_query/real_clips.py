"""Shared list of real review clips and locations for reusable visual grids."""
from action_cache_paths import action_cache

KEYS=('korean','portrait','real','full2','full1','black')

def real_grid(key):
    if key not in KEYS:raise KeyError(key)
    name=f'real_{key}.npz'
    previous=action_cache('roll_scale')/name
    if previous.is_file():return previous
    return action_cache('real_grids')/name
