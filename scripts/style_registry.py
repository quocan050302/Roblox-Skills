#!/usr/bin/env python3
"""Versioned art-direction style registry for unified `roblox-animation` (R2.A2).

Fail-closed validation of style IDs (`ROBLOX_BLOX_V1`, `ROBLOX_CLASSIC_STORY_R2`).
Zero `bpy` imports so style lookup & validation work cleanly in pure Python tests.
"""
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES_PATH = REPO_ROOT / 'kit' / 'styles' / 'profiles.json'


def load_style_registry(path=None):
    p = Path(path) if path else PROFILES_PATH
    return json.loads(p.read_text(encoding='utf8'))


def valid_style_ids(path=None):
    return set(load_style_registry(path).get('profiles', {}).keys())


def resolve_style_profile(style_id=None, path=None):
    """Resolve a style profile by ID. Raises ValueError on unknown style ID (fail-closed)."""
    reg = load_style_registry(path)
    profiles = reg.get('profiles', {})
    if not style_id:
        default_id = reg.get('default_legacy', 'ROBLOX_BLOX_V1')
        return dict(profiles[default_id])
    sid = str(style_id)
    if sid not in profiles:
        raise ValueError(f'Unknown style profile {sid!r}; valid profiles: {sorted(profiles.keys())}')
    return dict(profiles[sid])
