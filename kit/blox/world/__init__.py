"""Opt-in R3 Open-Source World Building Engine for unified `roblox-animation` (A0-A10).

Preserves 100% of R2 legacy places (`kit/blox/places.py`, `sets.py`) when `spec['world']` is omitted.
"""
from .world_schema import (
    WORLD_SCHEMA_VERSION,
    normalize_world_spec,
    validate_world_spec,
    compute_world_plan_hash,
)

__all__ = [
    'WORLD_SCHEMA_VERSION',
    'normalize_world_spec',
    'validate_world_spec',
    'compute_world_plan_hash',
]
