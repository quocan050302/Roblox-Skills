#!/usr/bin/env python3
"""Deterministic Voice Casting & Persistence Director (Stage A6).

Resolves role casting from `voice_registry`, persists `CASTING.json`, enforces distinct
voices for distinct speaking characters, preserves explicit user overrides, and never
silently swaps a character's voice mid-run.
"""
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import voice_registry

# Audition-ready default suggestions by common story archetype
ROLE_DEFAULTS = {
    'narrator': 'RBX-NR-01',
    'narrator_female': 'RBX-NR-02',
    'narrator_suspense': 'RBX-NR-03',
    'narrator_emotional': 'RBX-NR-04',
    'protagonist': 'RBX-YM-02',
    'noah': 'RBX-YM-02',
    'classmate': 'RBX-YM-06',
    'boy': 'RBX-YM-05',
    'scared_boy': 'RBX-YM-05',
    'friend': 'RBX-YM-01',
    'rival': 'RBX-YM-08',
    'female_lead': 'RBX-YF-01',
}


def cast_roles(
    roles: List[Dict[str, Any]],
    preferences: Optional[Dict[str, str]] = None,
    locale: str = 'en-US',
    seed: int = 42,
    require_distinct: bool = True,
) -> Dict[str, Any]:
    """Deterministically cast a list of role dicts (`{name, archetype, emotion?, voice?}`)."""
    prefs = dict(preferences or {})
    used_ids = set()
    used_speakers = set()
    assignments: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []

    all_ready = voice_registry.list_profiles(locale=locale, ready_only=True)
    if not all_ready:
        all_ready = voice_registry.list_profiles(ready_only=True)

    for r in roles:
        name = str(r['name'])
        archetype = str(r.get('archetype') or r.get('role') or name).lower()
        emotion = r.get('emotion')
        explicit = prefs.get(name) or r.get('voice')
        fallback_used = False
        fallback_reason = None

        if explicit:
            prof = voice_registry.resolve_voice(explicit, language=locale, emotion=emotion)
            if not prof.get('ready', False):
                raise RuntimeError(f'Explicitly requested voice "{explicit}" for "{name}" is not READY in local cache (BLOCKED)')
        else:
            cand_id = ROLE_DEFAULTS.get(archetype) or ROLE_DEFAULTS.get(name.lower())
            if cand_id:
                prof = voice_registry.resolve_voice(cand_id, language=locale, emotion=emotion)
            else:
                prof = voice_registry.resolve_voice(archetype, language=locale, emotion=emotion)

            if require_distinct and (prof['id'] in used_ids or prof.get('speaker_id') in used_speakers):
                # Pick deterministic unused profile from same group first, then any ready profile
                same_grp = [p for p in all_ready if p.get('group') == prof.get('group') and p['id'] not in used_ids and p.get('speaker_id') not in used_speakers]
                pool = same_grp or [p for p in all_ready if p['id'] not in used_ids and p.get('speaker_id') not in used_speakers]
                if pool:
                    idx = int(hashlib.sha256(f'{seed}:{name}:{archetype}'.encode('utf8')).hexdigest(), 16) % len(pool)
                    fallback_reason = f'Avoided voice collision with {prof["id"]}'
                    prof = dict(pool[idx])
                    fallback_used = True
                else:
                    warnings.append(f'Could not assign unique voice for {name}; reused {prof["id"]}')

        used_ids.add(prof['id'])
        if prof.get('speaker_id'):
            used_speakers.add(prof['speaker_id'])
        assignments[name] = {
            'character': name,
            'archetype': archetype,
            'profile_id': prof['id'],
            'speaker_id': prof.get('speaker_id'),
            'source_kind': prof.get('source_kind'),
            'blend': prof.get('blend'),
            'locale': prof.get('locale', locale),
            'default_speed': float(r.get('speed', prof.get('default_speed', 1.0))),
            'spec_hash': prof.get('spec_hash'),
            'explicit_override': bool(explicit),
            'fallback_used': fallback_used,
            'fallback_reason': fallback_reason,
            'ready': bool(prof.get('ready', False)),
        }

    return {
        'schema_version': '1.0',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'locale': locale,
        'seed': int(seed),
        'distinct_profile_count': len({a['profile_id'] for a in assignments.values()}),
        'roles': assignments,
        'warnings': warnings,
        'human_listening_approval': 'PENDING_HUMAN_REVIEW',
    }


def save_casting(casting: Dict[str, Any], path: str) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(casting, indent=2), encoding='utf8')
    os.replace(tmp, p)
    return str(p)


def load_casting(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding='utf8'))
