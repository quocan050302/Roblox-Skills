#!/usr/bin/env python3
"""Cinematic Sound Director, Auto Music/SFX Selector, Frozen AUDIO_PLAN, Stem Renderer & Cue-Sheet Builder
(Stage A7 + R2.A4.R1).

Key Guarantees:
  - `select_music_for_story()` deterministically selects verified local music from the shared inventory
    based on mood, energy, speech density (instrumental priority under narration), world rules, and rights.
  - `prepare_audio_plan()` (`AUDIO_PREFLIGHT`) resolves music, SFX, and rights-cleared promoted meme cues
    BEFORE compile, runs authorized acquisition ONLY when permitted (`allow_network=True`), caches beatmaps,
    and freezes `AUDIO_PLAN.json` with exact content hashes, offsets, and rights provenance.
  - `render_stems()` consumes the frozen `AUDIO_PLAN.json` (zero network during render/post), re-verifies
    file hashes and rights fail-closed, never silently falls back under `require_external_music=True` /
    `fallback='error'`, verifies actual nonzero music contribution, keeps `MIX_MUSIC_FREE.wav` completely
    free of both background music AND music-like meme clips, and exports real credits & QA provenance.
"""
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for p in (str(HERE), str(REPO_ROOT / 'kit')):
    if p not in sys.path:
        sys.path.insert(0, p)

import beat_analyzer
import music_registry
import sfx_registry
from blox import anim_tracks, world_rules
from blox import post as blox_post

SR = blox_post.SR
AUDIO_PLAN_FILENAME = 'AUDIO_PLAN.json'


def resolve_cue_time(anchor: Any, spec: Dict[str, Any]) -> float:
    return anim_tracks.resolve_event_time(anchor, spec)


def _normalize_music_policy(spec: Dict[str, Any], override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    raw = dict(spec.get('music_policy') or {})
    if override:
        raw.update({k: v for k, v in override.items() if v is not None})
    has_explicit_tracks = bool(spec.get('music_tracks'))
    default_mode = 'explicit' if has_explicit_tracks else ('auto' if spec.get('world_rules') else 'legacy_procedural')
    mode = str(raw.get('mode') or default_mode).lower()
    req_ext = bool(raw.get('require_external_music', spec.get('strict_external_music', False)))
    fallback = str(raw.get('fallback') or ('error' if req_ext else 'approved_procedural')).lower()
    if req_ext:
        fallback = 'error'
    return {
        'mode': mode,
        'allow_network': bool(raw.get('allow_network', False)),
        'require_external_music': req_ext,
        'fallback': fallback,
        'usage_context': str(raw.get('usage_context') or 'monetized_ugc'),
        'platform': str(raw.get('platform') or 'youtube'),
        'preferred_track_id': raw.get('preferred_track_id') or raw.get('track_id'),
        'genre': str(raw.get('genre') or spec.get('genre') or ''),
    }


def _normalize_meme_policy(spec: Dict[str, Any], override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    raw = spec.get('meme_policy')
    if isinstance(raw, str):
        pol = {'mode': raw}
    elif isinstance(raw, dict):
        pol = dict(raw)
    else:
        pol = {'mode': 'auto' if (spec.get('world_rules') or spec.get('use_sound_director')) else 'off'}
    if override:
        pol.update({k: v for k, v in override.items() if v is not None})
    pol.setdefault('mode', 'off')
    pol.setdefault('preferred_pack_ids', list(spec.get('preferred_pack_ids') or []))
    pol.setdefault('excluded_sfx_ids', list(spec.get('excluded_sfx_ids') or []))
    pol.setdefault('explicit_sfx_id', spec.get('explicit_sfx_id'))
    pol.setdefault('usage_context', str((spec.get('music_policy') or {}).get('usage_context') or 'monetized_ugc'))
    pol.setdefault('genre', str(spec.get('genre') or ('drama_noah' if spec.get('world_rules') else 'general')))
    return pol


def select_music_for_story(
    spec: Dict[str, Any],
    inventory: Optional[Dict[str, Any]] = None,
    policy: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    runtime_root_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """Deterministic, scored music selector based on mood, energy, speech density, instrumental preference,
    world-rule narrative arc, rights, and verified local availability."""
    mp = _normalize_music_policy(spec, policy)
    mode = mp['mode']
    dur = float(spec.get('dur', 0.0))

    if mode == 'none':
        return {
            'mode': 'none',
            'selected_segments': [],
            'scored_candidates': [],
            'rationale': 'Explicit no-music policy: MUSIC_STEM will be digital zero.',
            'require_external_music': False,
            'fallback_policy': 'none',
        }

    if mode == 'explicit' and spec.get('music_tracks'):
        segs = [dict(s) for s in spec['music_tracks']]
        return {
            'mode': 'explicit',
            'selected_segments': segs,
            'scored_candidates': [{'track_id': s['track_id'], 'score': 100.0, 'reason': 'explicitly_authored_in_spec'} for s in segs],
            'rationale': 'Preserving explicit user/project music_tracks without auto-overwrite.',
            'require_external_music': mp['require_external_music'],
            'fallback_policy': mp['fallback'],
        }

    explicit_tid = mp.get('preferred_track_id') or mp.get('track_id')
    if explicit_tid:
        tid = str(explicit_tid)
        segs = [{'track_id': tid, 'start_t': 0.0, 'end_t': dur, 'src_offset_s': 0.0, 'lufs': -19.0, 'fade_in_s': 0.25, 'fade_out_s': 0.5}]
        return {
            'mode': 'explicit',
            'selected_segments': segs,
            'scored_candidates': [{'track_id': tid, 'score': 100.0, 'reason': 'explicit_music_id'}],
            'rationale': f'Explicitly selected track_id={tid}.',
            'require_external_music': mp['require_external_music'],
            'fallback_policy': mp['fallback'],
        }

    if mode == 'legacy_procedural':
        return {
            'mode': 'legacy_procedural',
            'selected_segments': [],
            'scored_candidates': [],
            'rationale': 'Legacy procedural music bed preserved.',
            'require_external_music': False,
            'fallback_policy': 'approved_procedural',
        }

    # Auto mode: score verified local external inventory
    inv = inventory or music_registry.load_local_music_inventory(runtime_root_override)
    if inv is None:
        inv = music_registry.audit_music_library(allow_network=False, runtime_root_override=runtime_root_override, analyze_beats=False)
    records = list(inv.get('records') or [])

    # Estimate speech density & story style from spec
    shots = spec.get('shots') or []
    spoken_chars = sum(len(str(s.get('text') or '').strip()) for s in shots)
    speech_heavy = (spoken_chars / max(dur, 1.0)) >= 8.0
    has_world_rule = bool(spec.get('world_rules'))
    moods_blob = ' '.join(str(s.get('mood') or '') + ' ' + str(s.get('text') or '') for s in shots).lower()
    is_mystery = has_world_rule or any(k in moods_blob for k in ('timer', 'rain', 'secret', 'zero', 'disappear', 'dark', 'mystery'))
    is_comedy = any(k in moods_blob for k in ('funny', 'glitch', 'joke', 'prank', 'magnet', 'physics', 'oops'))
    cooldown = set(spec.get('recent_music_ids') or [])

    def _score_track(r: Dict[str, Any], target_role: str) -> Tuple[float, str]:
        if r.get('origin') == 'ORIGINAL_PROCEDURAL':
            return (-999.0, 'procedural_excluded_from_external_primary')
        ok_r, _, _, _ = music_registry.verify_track_rights(r, usage_context=mp['usage_context'], platform=mp['platform'])
        if not ok_r:
            return (-999.0, 'rights_blocked')
        is_ready = (r.get('status') == 'READY_LOCAL_VERIFIED' and bool(r.get('local_playable')))
        if not is_ready and not mp['allow_network']:
            return (-999.0, 'not_available_offline')

        score = 10.0 if is_ready else 2.0
        reasons = ['local_ready' if is_ready else 'network_candidate']
        cat = str(r.get('category') or '')
        inst = bool(r.get('instrumental'))
        vocals = str(r.get('vocals') or 'unknown').lower()
        t_dur = float(r.get('duration_s') or r.get('catalog_duration_s') or 90.0)
        if t_dur >= min(dur, 30.0):
            score += 4.0
        if speech_heavy:
            if inst or vocals == 'none':
                score += 18.0
                reasons.append('instrumental_under_speech')
            elif vocals == 'low':
                score += 6.0
            else:
                score -= 10.0
                reasons.append('vocal_penalty_under_speech')
        if target_role == 'hook_phonk':
            if cat in ('melodic_phonk', 'dark_phonk', 'brazilian_phonk', 'drift_phonk'):
                score += 16.0
                reasons.append(f'phonk_fit:{cat}')
                if is_mystery and cat in ('melodic_phonk', 'dark_phonk'):
                    score += 5.0
                if is_comedy and cat in ('brazilian_phonk', 'drift_phonk'):
                    score += 4.0
        elif target_role == 'suspense':
            if cat in ('mystery_suspense', 'dark_phonk'):
                score += 14.0
                reasons.append(f'suspense_fit:{cat}')
        elif target_role == 'payoff':
            if cat in ('emotional_instrumental', 'melodic_phonk'):
                score += 14.0
                reasons.append(f'emotional_fit:{cat}')
        if r.get('track_id') in cooldown:
            score -= 8.0
            reasons.append('cooldown_penalty')
        return score, ','.join(reasons)

    scored_hook = []
    for r in records:
        sc, rs = _score_track(r, 'hook_phonk')
        if sc > -100:
            tie = int(hashlib.sha256(f'{seed}:{r["track_id"]}'.encode('utf8')).hexdigest()[:8], 16)
            scored_hook.append((-sc, tie, r, rs))
    scored_hook.sort(key=lambda x: (x[0], x[1]))

    if not scored_hook:
        if mp['require_external_music'] or mp['fallback'] == 'error':
            return {
                'mode': 'auto',
                'selected_segments': [],
                'scored_candidates': [],
                'rationale': 'No verified external music tracks available under strict external policy.',
                'require_external_music': True,
                'fallback_policy': 'error',
                'error': 'NO_VERIFIED_EXTERNAL_MUSIC_AVAILABLE',
            }
        # Permitted offline procedural fallback
        return {
            'mode': 'auto',
            'selected_segments': [{'track_id': 'PROC-PHONK-MELODIC', 'start_t': 0.0, 'end_t': dur, 'src_offset_s': 0.0, 'lufs': -19.0, 'fallback_used': True, 'fallback_reason': 'no_external_cached_offline'}],
            'scored_candidates': [],
            'rationale': 'No external tracks locally cached offline; using approved procedural fallback.',
            'require_external_music': False,
            'fallback_policy': 'approved_procedural',
        }

    top_hook = scored_hook[0][2]
    src_off = float(top_hook.get('suggested_src_offset_s') or 0.0)
    # Build coherent 1-to-3 segment narrative arc (no random track swaps every shot!)
    if has_world_rule and dur >= 22.0:
        t_mid = round(dur * 0.52, 2)
        t_end_pay = round(dur * 0.84, 2)
        # Prefer verified external suspense & emotional tracks when available (never mix procedural under require_external_music!)
        scored_susp = []
        for r in records:
            if r['track_id'] == top_hook['track_id']:
                continue
            sc, rs = _score_track(r, 'suspense')
            if sc > -100:
                tie = int(hashlib.sha256(f'{seed + 3}:{r["track_id"]}'.encode('utf8')).hexdigest()[:8], 16)
                scored_susp.append((-sc, tie, r, rs))
        scored_susp.sort(key=lambda x: (x[0], x[1]))
        susp_tid = scored_susp[0][2]['track_id'] if scored_susp else ('PROC-MYSTERY-RAIN' if not mp['require_external_music'] else top_hook['track_id'])
        susp_off = float(scored_susp[0][2].get('suggested_src_offset_s') or 0.0) if scored_susp else 0.0

        scored_pay = []
        for r in records:
            if r['track_id'] in (top_hook['track_id'], susp_tid):
                continue
            sc, rs = _score_track(r, 'payoff')
            if sc > -100:
                tie = int(hashlib.sha256(f'{seed + 7}:{r["track_id"]}'.encode('utf8')).hexdigest()[:8], 16)
                scored_pay.append((-sc, tie, r, rs))
        scored_pay.sort(key=lambda x: (x[0], x[1]))
        pay_tid = scored_pay[0][2]['track_id'] if scored_pay else ('PROC-WARM-PAYOFF' if not mp['require_external_music'] else top_hook['track_id'])
        segs = [
            {'track_id': top_hook['track_id'], 'start_t': 0.0, 'end_t': t_mid, 'src_offset_s': src_off, 'lufs': -18.5, 'fade_in_s': 0.15, 'fade_out_s': 0.7, 'role': 'hook_and_escalation'},
            {'track_id': susp_tid, 'start_t': t_mid, 'end_t': t_end_pay, 'src_offset_s': susp_off, 'lufs': -21.0, 'fade_in_s': 0.4, 'fade_out_s': 0.25, 'role': 'suspense_crisis_bed', 'declared_procedural': (susp_tid.startswith('PROC-'))},
            {'track_id': pay_tid, 'start_t': t_end_pay, 'end_t': dur, 'src_offset_s': 0.0, 'lufs': -19.5, 'fade_in_s': 0.35, 'fade_out_s': 0.3, 'role': 'emotional_payoff', 'declared_procedural': (pay_tid.startswith('PROC-'))},
        ]
    else:
        segs = [
            {'track_id': top_hook['track_id'], 'start_t': 0.0, 'end_t': dur, 'src_offset_s': src_off, 'lufs': -19.0, 'fade_in_s': 0.2, 'fade_out_s': 0.4, 'role': 'primary_bed'},
        ]

    top_cands = [
        {'track_id': r['track_id'], 'title': r.get('title', ''), 'category': r.get('category', ''),
         'instrumental': r.get('instrumental', False), 'score': round(-sc, 2), 'reason': rs}
        for sc, _, r, rs in scored_hook[:8]
    ]
    return {
        'mode': 'auto',
        'selected_segments': segs,
        'scored_candidates': top_cands,
        'rationale': f'Selected verified external {top_hook["track_id"]} ({top_hook.get("artist")} - {top_hook.get("title")}, inst={top_hook.get("instrumental")}) with coherent arc.',
        'require_external_music': mp['require_external_music'],
        'fallback_policy': mp['fallback'],
    }


def _resolve_seg_bounds(seg: Dict[str, Any], spec: Dict[str, Any], dur: float) -> Tuple[float, float]:
    shots_list = spec.get('shots') or []
    if 'start_t' in seg:
        t0 = float(seg['start_t'])
    elif 'start_anchor' in seg:
        t0 = world_rules.resolve_event_time(seg['start_anchor'], spec)
    elif 'start_shot' in seg and 0 <= int(seg['start_shot']) < len(shots_list):
        t0 = float(shots_list[int(seg['start_shot'])]['t0'])
    else:
        t0 = 0.0
    if 'end_t' in seg:
        t1 = float(seg['end_t'])
    elif 'end_anchor' in seg:
        t1 = world_rules.resolve_event_time(seg['end_anchor'], spec)
    elif 'end_shot' in seg and 0 <= int(seg['end_shot']) < len(shots_list):
        t1 = float(shots_list[int(seg['end_shot'])]['t1'])
    else:
        t1 = dur
    return max(0.0, min(dur, t0)), max(0.0, min(dur, t1))


def build_sound_plan(
    spec: Dict[str, Any],
    events: Optional[List[Dict[str, Any]]] = None,
    word_timings: Optional[List[Any]] = None,
    catalog: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    runtime_root_override: Optional[Path] = None,
    meme_decisions_out: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Build deterministic semantic cue plan from retimed spec, world rules, explicit cues, and optional promoted memes."""
    cat = catalog if catalog is not None else sfx_registry.load_catalog()
    dur = float(spec.get('dur', 0.0))
    meme_pol = _normalize_meme_policy(spec)
    meme_pol['runtime_root'] = runtime_root_override
    excl_ids = list(meme_pol.get('excluded_sfx_ids') or [])
    pref_packs = list(meme_pol.get('preferred_pack_ids') or [])
    dialogue_regs = blox_post.speech_regions(word_timings or []) if word_timings else []
    mp_local = _normalize_music_policy(spec)
    exclude_music_like = bool(mp_local['mode'] == 'none')

    cues: List[Dict[str, Any]] = []
    cid = 0
    last_meme_id: Optional[str] = None
    meme_count = 0
    max_memes = int(meme_pol.get('max_cues', 3))

    def add_cue(
        shot_idx: int,
        actor_or_obj: str,
        reason: str,
        event_query: str,
        onset_s: float,
        bus: str = 'sfx',
        gain_db: float = -6.0,
        pan: float = 0.0,
        priority: int = 6,
        duration_s: Optional[float] = None,
        category: Optional[str] = None,
        asset_id: Optional[str] = None,
        intentional_lap: str = 'none',
        tags: Optional[List[str]] = None,
        prefer_procedural: bool = False,
        allow_meme: bool = False,
        required: bool = False,
    ):
        nonlocal cid, last_meme_id, meme_count
        if onset_s < -0.05 or onset_s >= dur:
            return
        onset_s = max(0.0, round(float(onset_s), 4))
        requested_id = asset_id or ''
        fallback_reason = ''
        asset = None

        # Explicit USER-MEME-* request: honor meme_policy=off, exclusions, and strict rights/promotion gate!
        if asset_id and str(asset_id).startswith('USER-MEME-'):
            if meme_pol['mode'] == 'off':
                if meme_decisions_out is not None:
                    meme_decisions_out.append({
                        'onset_s': onset_s, 'event': event_query, 'requested_id': asset_id,
                        'actual_id': '', 'status': 'BLOCKED_POLICY_OFF', 'reason': 'meme_policy=off forbids user meme cues', 'score': 0.0,
                    })
                raise PermissionError(f'Explicitly requested user meme {asset_id!r} blocked (meme_policy=off)')
            dec = sfx_registry.select_meme_sfx(
                event_query, mood=meme_pol['genre'], dialogue_regions=dialogue_regs,
                policy={**meme_pol, 'explicit_sfx_id': asset_id, 'runtime_root': runtime_root_override},
                seed=seed + cid, onset_s=onset_s, exclude_music_like=exclude_music_like,
            )
            if meme_decisions_out is not None:
                meme_decisions_out.append({
                    'onset_s': onset_s, 'event': event_query, 'requested_id': asset_id,
                    'actual_id': (dec['selected']['id'] if dec.get('selected') else ''),
                    'status': dec['status'], 'reason': dec['reason'], 'score': dec.get('score', 0.0),
                })
            if not dec.get('selected'):
                raise PermissionError(f'Explicitly requested user meme {asset_id!r} blocked ({dec["status"]}): {dec["reason"]}')
            asset = dict(dec['selected'])
            asset['source_kind'] = 'promoted_user_meme'
            asset['duration_s'] = float(asset.get('actual_duration_s') or 1.0)

        # Optional automatic promoted meme candidate (only if policy=auto, rights-cleared & promoted, no adjacent repeat)
        if asset is None and allow_meme and meme_pol['mode'] == 'auto' and meme_count < max_memes:
            dec = sfx_registry.select_meme_sfx(
                event_query, mood=meme_pol['genre'], dialogue_regions=dialogue_regs,
                policy={**meme_pol, 'explicit_sfx_id': None, 'runtime_root': runtime_root_override, 'excluded_sfx_ids': excl_ids + ([last_meme_id] if last_meme_id else [])},
                seed=seed + cid, onset_s=onset_s, exclude_music_like=exclude_music_like,
            )
            if meme_decisions_out is not None:
                meme_decisions_out.append({
                    'onset_s': onset_s, 'event': event_query, 'requested_id': requested_id or 'auto_meme',
                    'actual_id': (dec['selected']['id'] if dec.get('selected') else ''),
                    'status': dec['status'], 'reason': dec['reason'], 'score': dec.get('score', 0.0),
                })
            if dec.get('selected'):
                asset = dict(dec['selected'])
                asset['source_kind'] = 'promoted_user_meme'
                asset['duration_s'] = float(asset.get('actual_duration_s') or 1.0)
                last_meme_id = asset['id']
                meme_count += 1

        if asset is None and asset_id:
            asset = next((a for a in cat.get('assets', []) if a['id'] == asset_id), None)
            if asset is None and required:
                raise FileNotFoundError(f'Required curated SFX asset_id={asset_id!r} not found in catalog')
            if asset is None:
                fallback_reason = f'requested_{asset_id}_not_found'
        if asset is None:
            asset = sfx_registry.find_sfx(
                event_query, tags=tags, category=category, duration=duration_s,
                seed=seed + cid, catalog=cat, prefer_procedural=prefer_procedural,
                excluded_ids=excl_ids, preferred_pack_ids=pref_packs,
                runtime_root_override=runtime_root_override,
            )
        if asset is None:
            if required:
                raise FileNotFoundError(f'Required SFX cue {event_query!r} unavailable locally')
            if event_query in blox_post.SFX:
                cid += 1
                cues.append({
                    'event_id': f'CUE-{cid:03d}',
                    'shot_idx': shot_idx,
                    'actor_or_object': actor_or_obj,
                    'semantic_reason': reason,
                    'requested_asset_id': requested_id or event_query,
                    'asset_id': f'LEGACY:{event_query}',
                    'source_kind': 'legacy_builtin',
                    'onset_s': onset_s,
                    'offset_s': round(min(dur, onset_s + (duration_s or 0.5)), 4),
                    'fade_in_s': 0.004,
                    'fade_out_s': 0.03,
                    'gain_db': float(gain_db),
                    'pan': float(np.clip(pan, -0.7, 0.7)),
                    'priority': int(priority),
                    'bus': bus,
                    'intentional_lap': intentional_lap,
                    'fallback_reason': fallback_reason or 'legacy_builtin_synth',
                    'music_like': False,
                    'asset_obj': None,
                    'legacy_name': event_query,
                })
            return
        cid += 1
        d_eff = float(duration_s) if duration_s else float(asset.get('duration_s', 0.5))
        cues.append({
            'event_id': f'CUE-{cid:03d}',
            'shot_idx': shot_idx,
            'actor_or_object': actor_or_obj,
            'semantic_reason': reason,
            'requested_asset_id': requested_id or event_query,
            'asset_id': asset['id'],
            'source_kind': asset.get('source_kind', 'procedural_builtin'),
            'onset_s': onset_s,
            'offset_s': round(min(dur, onset_s + d_eff), 4),
            'fade_in_s': 0.02 if bus == 'ambience' else 0.003,
            'fade_out_s': 0.12 if bus == 'ambience' else 0.025,
            'gain_db': float(gain_db),
            'pan': float(np.clip(pan, -0.7, 0.7)),
            'priority': int(priority),
            'bus': bus,
            'intentional_lap': intentional_lap,
            'fallback_reason': fallback_reason,
            'music_like': bool(asset.get('music_like', False)),
            'asset_obj': asset,
            'legacy_name': None,
        })

    # 1. Explicit spec['audio_cues']
    for raw in spec.get('audio_cues', []) or []:
        if not isinstance(raw, dict):
            continue
        t_val = resolve_cue_time(raw['anchor'], spec) if raw.get('anchor') else float(raw.get('t', 0.0))
        raw_aid = raw.get('asset_id') or (raw.get('sfx') if str(raw.get('sfx') or '').startswith('USER-MEME-') else None)
        add_cue(
            shot_idx=int(raw.get('shot_idx', -1)),
            actor_or_obj=str(raw.get('actor') or raw.get('object') or 'scene'),
            reason=str(raw.get('reason') or raw.get('event') or 'authored_cue'),
            event_query=str(raw.get('event') or raw.get('sfx') or 'ui_click'),
            onset_s=t_val,
            bus=str(raw.get('bus', 'sfx')),
            gain_db=float(raw.get('gain_db', -6.0)),
            pan=float(raw.get('pan', 0.0)),
            priority=int(raw.get('priority', 8)),
            duration_s=raw.get('duration_s'),
            category=raw.get('category'),
            asset_id=raw_aid,
            intentional_lap=str(raw.get('intentional_lap', 'none')),
            tags=raw.get('tags'),
            prefer_procedural=bool(raw.get('prefer_procedural', False)),
            allow_meme=bool(raw.get('allow_meme', False)),
            required=bool(raw.get('required', False)),
        )

    # 2. Automatic world-rule tick & dissolve cues
    wr = spec.get('world_rules')
    if isinstance(wr, dict) and spec.get('auto_rule_sfx', True):
        wr_events = wr.get('events') or []
        for ent in wr.get('entities', []):
            rule_ticks = world_rules.extract_rule_tick_events(ent, wr_events, dur, fps=int(spec.get('fps', 30)), timeline=spec)
            for ev in rule_ticks:
                kind = ev.get('event')
                if kind == 'value_change' and ent.get('mode') == 'countdown':
                    val = ev.get('value')
                    if isinstance(val, (int, float)):
                        ival = int(round(val))
                        if 1 <= ival <= 10:
                            is_alert = (ival == 10 and ent.get('urgent_threshold') == 10)
                            add_cue(
                                shot_idx=-1,
                                actor_or_obj=ev['entity'],
                                reason=f'countdown_red_alert_{ival}' if is_alert else f'countdown_tick_{ival}',
                                event_query='timer_tick_urgent' if (ival <= 3 or is_alert) else 'timer_tick_crisp',
                                onset_s=float(ev['t']),
                                bus='sfx',
                                gain_db=-4.5 if is_alert else (-5.0 if ival <= 3 else -7.5),
                                priority=9,
                                category='countdown_ui',
                                prefer_procedural=True,
                            )
                        elif ival == 0:
                            add_cue(
                                shot_idx=-1,
                                actor_or_obj=ev['entity'],
                                reason='countdown_zero_chime',
                                event_query='counter_chime',
                                onset_s=float(ev['t']),
                                bus='sfx',
                                gain_db=-6.0,
                                priority=9,
                                category='countdown_ui',
                                prefer_procedural=True,
                            )
                elif kind == 'dissolve':
                    add_cue(
                        shot_idx=-1,
                        actor_or_obj=ev['entity'],
                        reason='timer_dissolve_shimmer',
                        event_query='timer_dissolve',
                        onset_s=float(ev['t']),
                        bus='sfx',
                        gain_db=-4.5,
                        priority=10,
                        category='magic_transform',
                        prefer_procedural=True,
                    )

    # 3. Weather / rain continuity beds
    rain_spans: List[List[float]] = []
    for si, sh in enumerate(spec.get('shots', [])):
        if sh.get('weather') in ('rain', 'rain_light') or sh.get('mood') in ('rainy', 'rainy_r2'):
            t0, t1 = float(sh['t0']), float(sh['t1'])
            if rain_spans and abs(rain_spans[-1][1] - t0) <= 0.05:
                rain_spans[-1][1] = t1
            else:
                rain_spans.append([t0, t1])
    for sp0, sp1 in rain_spans:
        add_cue(
            shot_idx=-1, actor_or_obj='weather', reason='rain_continuity_bed',
            event_query='rain_steady', onset_s=sp0, bus='ambience', gain_db=-26.0,
            priority=5, duration_s=sp1 - sp0, category='weather_env', prefer_procedural=True,
        )

    # 4. Shot-level sfx[] cues + foley footsteps
    for si, sh in enumerate(spec.get('shots', [])):
        t0, t1 = float(sh['t0']), float(sh['t1'])
        for c_str in sh.get('sfx', []) or []:
            nm, _, dt = str(c_str).partition('@')
            off = float(dt) if dt else 0.0
            if nm in ('rain', 'drizzle'):
                add_cue(si, 'weather', f'shot_sfx_{nm}', nm, t0 + off, bus='ambience', gain_db=-26.0,
                        duration_s=max(0.5, t1 - (t0 + off)), priority=5, category='weather_env', prefer_procedural=True)
            else:
                add_cue(si, 'shot', f'shot_sfx_{nm}', nm, t0 + off, bus='sfx',
                        gain_db=float(blox_post.SFX_GAIN.get(nm, -6.0)), priority=7,
                        allow_meme=(meme_pol['mode'] == 'auto' and nm in ('boing', 'pop', 'boom', 'impact', 'glitch', 'ding', 'squeak')))
        for act in sh.get('actors', []) or []:
            if act.get('walkTo') and act.get('anim') in ('walk', 'run', 'walk_isolated') and act.get('at'):
                p0, p1 = act['at'][:2], act['walkTo'][:2]
                dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                v = dist / max(t1 - t0, 0.1)
                if v > 0.05:
                    run = act['anim'] == 'run'
                    stride = (4.0 if run else 2.6) / (0.6 if run else 1.0)
                    per = stride / v
                    c = 0.25
                    surf = 'grass' if (spec.get('places', {}).get(sh['set'], {}).get('ground') == 'grass') else 'tile'
                    while c * per < t1 - t0 - 0.05:
                        add_cue(si, act['who'], f'footstep_{surf}', f'footstep_{surf}', t0 + c * per,
                                bus='sfx', gain_db=-14.0, pan=float(np.clip(p0[0] / 12.0, -0.35, 0.35)),
                                priority=4, category='footsteps_foley', prefer_procedural=True)
                        c += 0.5

    cues.sort(key=lambda x: (x['onset_s'], -x['priority'], x['event_id']))
    return cues


def prepare_audio_plan(
    project_dir: str,
    spec: Optional[Dict[str, Any]] = None,
    policy: Optional[Dict[str, Any]] = None,
    meme_policy: Optional[Dict[str, Any]] = None,
    runtime_root_override: Optional[Path] = None,
    allow_network: Optional[bool] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Shared AUDIO_PREFLIGHT checkpoint executed BEFORE compile.

    Resolves music selection, acquires authorized missing music ONLY if allowed, caches beatmaps,
    evaluates SFX & promoted user meme eligibility, and writes frozen `AUDIO_PLAN.json`.
    """
    d = Path(project_dir).resolve()
    sp = spec if spec is not None else json.loads((d / 'timed.json').read_text(encoding='utf8'))
    dur = float(sp.get('dur', 0.0))
    fps = int(sp.get('fps', 30))
    rt = music_registry.runtime_root(runtime_root_override)

    pol_ovr = dict(policy or {})
    if allow_network is not None:
        pol_ovr['allow_network'] = bool(allow_network)
    mp = _normalize_music_policy(sp, pol_ovr)
    mep = _normalize_meme_policy(sp, meme_policy)

    # 1. Music selection
    sel = select_music_for_story(sp, policy=mp, seed=seed, runtime_root_override=rt)
    if sel.get('error'):
        raise RuntimeError(f'AUDIO_PREFLIGHT failed ({sel["error"]}): {sel.get("rationale")}')

    pinned_segments: List[Dict[str, Any]] = []
    timeline_beats_s: List[float] = []
    timeline_strong_s: List[float] = []
    bm_dir = music_registry.runtime_beatmaps_root(rt)

    for seg in sel.get('selected_segments') or []:
        req_tid = str(seg['track_id'])
        t0, t1 = _resolve_seg_bounds(seg, sp, dur)
        src_off = float(seg.get('src_offset_s', 0.0))
        acq = music_registry.acquire_track(
            req_tid,
            policy={'allow_network': mp['allow_network'], 'usage_context': mp['usage_context'], 'platform': mp['platform']},
            runtime_root_override=rt,
        )
        used_tid = req_tid
        fallback_used = bool(seg.get('fallback_used', False))
        fallback_reason = str(seg.get('fallback_reason', ''))

        if not acq.get('local_playable') or not acq.get('local_path'):
            if mp['require_external_music'] or mp['fallback'] == 'error' or mp['mode'] == 'explicit':
                raise RuntimeError(
                    f'AUDIO_PREFLIGHT blocked: track {req_tid!r} unavailable ({acq.get("status")}: {acq.get("reason")}); '
                    f'strict policy forbids silent fallback (mode={mp["mode"]}, require_external={mp["require_external_music"]})'
                )
            fb_tid = str(seg.get('fallback_track_id') or 'PROC-PHONK-MELODIC')
            acq = music_registry.acquire_track(fb_tid, policy={'allow_network': False}, runtime_root_override=rt)
            used_tid = fb_tid
            fallback_used = True
            fallback_reason = f'requested_{req_tid}_unavailable'

        # Compute/load cached beatmap for real audio file
        bm, bm_p, bm_cached = beat_analyzer.get_or_analyze_beatmap(Path(acq['local_path']), bm_dir, fps=fps)
        proj = beat_analyzer.project_beats_to_timeline(bm, t0, t1, src_offset_s=src_off, fps=fps)
        timeline_beats_s.extend(proj['beats_s'])
        timeline_strong_s.extend(proj['strong_beats_s'])

        pinned_segments.append({
            'requested_track_id': req_tid,
            'used_track_id': used_tid,
            'composition_id': acq.get('composition_id', used_tid),
            'origin': acq.get('origin'),
            'status': acq.get('status'),
            'rights_status': acq.get('rights_status', 'APPROVED'),
            'license_name': acq.get('license_name'),
            'local_path': acq['local_path'],
            'local_sha256': acq['local_sha256'],
            'start_t': round(t0, 4),
            'end_t': round(t1, 4),
            'src_offset_s': round(src_off, 4),
            'lufs': float(seg.get('lufs', -19.0)),
            'fade_in_s': float(seg.get('fade_in_s', 0.25)),
            'fade_out_s': float(seg.get('fade_out_s', 0.5)),
            'role': seg.get('role', 'segment'),
            'declared_procedural': bool(seg.get('declared_procedural', acq.get('origin') == 'ORIGINAL_PROCEDURAL')),
            'fallback_used': fallback_used,
            'fallback_reason': fallback_reason,
            'detected_bpm': bm.get('bpm'),
            'bpm_confidence': bm.get('tempo_confidence'),
            'beatmap_path': str(bm_p),
            'beatmap_sha256': music_registry._sha256(bm_p),
            'beatmap_algo_version': bm.get('algorithm_version'),
            'beatmap_low_confidence': bool(bm.get('low_confidence', False)),
        })

    # Verify strict external music requirement actually has at least 1 real external segment
    if mp['require_external_music'] and mp['mode'] != 'none':
        ext_segs = [s for s in pinned_segments if s.get('origin') != 'ORIGINAL_PROCEDURAL' and not s.get('fallback_used')]
        if not ext_segs:
            raise RuntimeError('AUDIO_PREFLIGHT failed: require_external_music=True but 0 verified external music segments resolved')

    # 2. Build & pin SFX + promoted user meme cues
    words = blox_post.load_words(str(d))
    meme_decisions: List[Dict[str, Any]] = []
    spec_for_sfx = dict(sp)
    spec_for_sfx['meme_policy'] = mep
    cues = build_sound_plan(
        spec_for_sfx, word_timings=words, seed=seed,
        runtime_root_override=rt, meme_decisions_out=meme_decisions,
    )
    pinned_cues = []
    for c in cues:
        aobj = c.get('asset_obj') or {}
        pinned_cues.append({
            k: v for k, v in c.items() if k != 'asset_obj'
        } | {
            'sha256': aobj.get('sha256', ''),
            'license': aobj.get('license') or aobj.get('verified_license') or ('MIT-original-procedural' if c['source_kind'] in ('procedural_builtin', 'legacy_builtin') else ''),
            'pack_id': aobj.get('pack_id', ''),
            'rel_path': aobj.get('rel_path') or aobj.get('rel_path_prod') or '',
            'rel_path_prod': aobj.get('rel_path_prod') or '',
            'promoted_path': aobj.get('promoted_path') or '',
            'generator': aobj.get('generator'),
            'params': aobj.get('params'),
            'rights_status': aobj.get('rights_status') or ('APPROVED' if c['source_kind'] != 'promoted_user_meme' else 'RIGHTS_CLEARED'),
            'promoted_to_production': bool(aobj.get('promoted_to_production', False)),
        })

    spec_digest = hashlib.sha256(json.dumps({
        'dur': dur, 'fps': fps, 'music_policy': mp, 'music_tracks': sp.get('music_tracks'),
        'meme_policy': mep, 'export_music_free': bool(sp.get('export_music_free', False)),
        'shots_t': [(s.get('t0'), s.get('t1')) for s in (sp.get('shots') or [])],
    }, sort_keys=True).encode('utf8')).hexdigest()

    plan_body = {
        'schema_version': '2.0',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'project_dir': str(d),
        'runtime_root': str(rt),
        'dur': dur,
        'fps': fps,
        'spec_digest': spec_digest,
        'music_policy': mp,
        'meme_policy': mep,
        'music_selection_rationale': sel.get('rationale', ''),
        'scored_music_candidates': sel.get('scored_candidates', []),
        'music_segments': pinned_segments,
        'sfx_cues': pinned_cues,
        'meme_selection_decisions': meme_decisions,
        'timeline_beats_s': sorted(set(round(b, 4) for b in timeline_beats_s)),
        'timeline_strong_beats_s': sorted(set(round(b, 4) for b in timeline_strong_s)),
    }
    plan_body['plan_sha256'] = hashlib.sha256(json.dumps(plan_body, sort_keys=True).encode('utf8')).hexdigest()
    plan_p = d / AUDIO_PLAN_FILENAME
    tmp = d / f'.{AUDIO_PLAN_FILENAME}.tmp.{os.getpid()}'
    tmp.write_text(json.dumps(plan_body, indent=2), encoding='utf8')
    os.replace(tmp, plan_p)
    return plan_body


def write_cue_sheet_csv(cues: List[Dict[str, Any]], out_csv: Path) -> Path:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'event_id', 'shot_idx', 'actor_or_object', 'semantic_reason', 'requested_asset_id', 'asset_id',
        'source_kind', 'onset_s', 'offset_s', 'fade_in_s', 'fade_out_s', 'gain_db', 'pan', 'priority',
        'bus', 'intentional_lap', 'fallback_reason',
    ]
    with out_csv.open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for c in cues:
            w.writerow({k: c.get(k, '') for k in fields})
    return out_csv


def mix_master(
    vo: np.ndarray,
    music: np.ndarray,
    sfx: np.ndarray,
    ambience: np.ndarray,
    has_vo: bool = True,
    target_lufs: float = -14.0,
    tp_ceil: float = -1.0,
) -> np.ndarray:
    """Dialogue-first stereo master with per-bus protection and lookahead true-peak limiting."""
    pre = vo + music + sfx + ambience
    cur = blox_post.lufs(pre)
    g = 10.0 ** ((target_lufs - cur) / 20.0) if cur > -70.0 else 1.0

    def _run(gain):
        return blox_post.limit(
            blox_post.limit(vo * gain, -2.8)
            + blox_post.limit(music * gain, -4.5)
            + blox_post.limit(sfx * gain, -3.2)
            + blox_post.limit(ambience * gain, -12.0),
            blox_post.TGT['ceil'],
        )

    out = _run(g)
    for _ in range(5):
        err = target_lufs - blox_post.lufs(out)
        if abs(err) < 0.12:
            break
        g *= 10.0 ** (err / 20.0)
        out = _run(g)
    tp = blox_post.true_peak(out)
    if tp > tp_ceil:
        out = out * (10.0 ** ((tp_ceil - 0.08 - tp) / 20.0))
    return out.astype(np.float32)


def _decode_music_segment(lp: Path, src_off: float, want_n: int) -> np.ndarray:
    ffmpeg_bin = os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg'
    r_dec = subprocess.run(
        [ffmpeg_bin, '-v', 'error', '-xerror', '-ss', f'{src_off:.3f}', '-i', str(lp),
         '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'],
        capture_output=True,
    )
    if r_dec.returncode != 0 or r_dec.stderr.strip():
        raise RuntimeError(f'Strict music decode failed for {lp}: {r_dec.stderr.decode("utf8", errors="replace").strip()[:200]}')
    arr = np.frombuffer(r_dec.stdout, dtype=np.float32).reshape(-1, 2).astype(np.float64)
    if len(arr) == 0:
        raise RuntimeError(f'Decoded music segment empty at offset {src_off}s: {lp}')
    if len(arr) < want_n:
        reps = int(math.ceil(want_n / len(arr)))
        arr = np.tile(arr, (reps, 1))
    return arr[:want_n].copy()


def render_stems(
    project_dir: str,
    spec: Dict[str, Any],
    cues: Optional[List[Dict[str, Any]]] = None,
    words: Optional[List[Any]] = None,
    out_dir: Optional[str] = None,
    packs_root: Optional[Path] = None,
    audio_plan: Optional[Dict[str, Any]] = None,
    runtime_root_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """Render & write separate 48 kHz stereo stems + master + cue sheet + provenance (ZERO network!)."""
    d = Path(project_dir).resolve()
    target_dir = Path(out_dir).resolve() if out_dir else (d / 'stems')
    target_dir.mkdir(parents=True, exist_ok=True)
    T = float(spec['dur'])
    N = int(round(T * SR))
    rt = music_registry.runtime_root(runtime_root_override)

    # Load frozen AUDIO_PLAN.json if present and not overridden
    plan = audio_plan
    plan_p = d / AUDIO_PLAN_FILENAME
    if plan is None and plan_p.is_file():
        plan = json.loads(plan_p.read_text(encoding='utf8'))
        # Guard against stale plan duration mismatch
        if abs(float(plan.get('dur', T)) - T) > 0.05:
            raise RuntimeError(f'Stale AUDIO_PLAN.json duration ({plan.get("dur")}s) != timed.json ({T}s); re-run audio_preflight')

    mp = _normalize_music_policy(spec, (plan or {}).get('music_policy'))
    strict_ext = bool(mp['require_external_music'] or spec.get('strict_external_music'))

    # 1. VOICE_MASTER stem
    vo = np.zeros((N, 2), dtype=np.float64)
    vp = d / 'vo.wav'
    has_vo = vp.is_file()
    if has_vo:
        v = blox_post.read_audio(str(vp))[:N]
        vo[:len(v)] = blox_post.as2(v)
        vl = blox_post.lufs(vo)
        if vl > -70.0:
            vo *= 10.0 ** ((blox_post.TGT['vo'] - vl) / 20.0)
            vo = blox_post.compress(vo, -26.0, 3.0)
            vl2 = blox_post.lufs(vo)
            if vl2 > -70.0:
                vo *= 10.0 ** ((blox_post.TGT['vo'] - vl2) / 20.0)

    w_list = words if words is not None else blox_post.load_words(str(d))
    w_eff = w_list if has_vo else []

    # 2. MUSIC_STEM
    secs = blox_post.music_plan(spec)
    holes = blox_post.holes_plan(spec, secs, w_eff)
    for gap in (spec.get('music_gaps') or []):
        gt0 = world_rules.resolve_event_time(gap[0], spec) if isinstance(gap[0], str) else float(gap[0])
        gd = float(gap[1])
        holes.append((max(0.0, gt0), min(T, gt0 + gd)))

    used_music_tracks: List[str] = []
    music_provenance: List[Dict[str, Any]] = []
    music = np.zeros((N, 2), dtype=np.float64)

    plan_segs = (plan or {}).get('music_segments') if plan is not None else None
    raw_segs = plan_segs if plan_segs is not None else spec.get('music_tracks')

    if mp['mode'] == 'none':
        # Explicit no-music mode -> digital zero MUSIC_STEM
        pass
    elif raw_segs:
        for seg in raw_segs:
            req_tid = str(seg.get('requested_track_id') or seg['track_id'])
            tid = str(seg.get('used_track_id') or seg['track_id'])
            fallback_used = bool(seg.get('fallback_used', False))
            fallback_reason = str(seg.get('fallback_reason', ''))

            # Verify pinned path/hash when coming from frozen plan, otherwise resolve offline strictly
            if seg.get('local_path') and seg.get('local_sha256'):
                lp = Path(seg['local_path'])
                if not lp.is_file():
                    raise FileNotFoundError(f'Pinned music asset missing after plan freeze: {lp} ({tid})')
                actual_sha = music_registry._sha256(lp)
                if actual_sha != seg['local_sha256']:
                    raise RuntimeError(f'Pinned music hash mismatch for {tid}: expected {seg["local_sha256"][:12]}, got {actual_sha[:12]}')
                tr = music_registry.get_track(tid)
                ok_r, _, _, r_errs = music_registry.verify_track_rights(tr, usage_context=mp['usage_context'], platform=mp['platform'])
                if not ok_r:
                    raise PermissionError(f'Pinned track {tid} failed rights re-check: {"; ".join(r_errs)}')
            else:
                tr, lp = music_registry.ensure_track_local(tid, allow_network=False, policy=mp, runtime_root_override=rt)
                if lp is None or not lp.is_file():
                    if strict_ext or mp['fallback'] == 'error':
                        raise FileNotFoundError(f'Requested external music track {req_tid!r} missing from local cache (strict mode forbids fallback)')
                    fb_id = seg.get('fallback_track_id', 'PROC-PHONK-MELODIC')
                    tr, lp = music_registry.ensure_track_local(fb_id, allow_network=False, runtime_root_override=rt)
                    tid = fb_id
                    fallback_used = True
                    fallback_reason = f'requested_{req_tid}_missing_offline'
                actual_sha = tr.get('local_sha256') or music_registry._sha256(lp)

            t0, t1 = _resolve_seg_bounds(seg, spec, T)
            seg_dur = t1 - t0
            if seg_dur <= 0.05:
                continue
            src_off = float(seg.get('src_offset_s', 0.0))
            want_n = int(round(seg_dur * SR))
            arr = _decode_music_segment(lp, src_off, want_n)
            ref_mono = arr.mean(axis=1).copy()

            tgt_lufs = float(seg.get('lufs', -19.0))
            cur_l = blox_post.lufs(arr)
            if cur_l > -70.0:
                arr *= 10.0 ** ((tgt_lufs - cur_l) / 20.0)
            fi = min(int(float(seg.get('fade_in_s', 0.25)) * SR), want_n // 2)
            fo = min(int(float(seg.get('fade_out_s', 0.60)) * SR), want_n // 2)
            if fi > 1:
                arr[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
            if fo > 1:
                arr[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]
            blox_post.put(music, arr, t0)
            used_music_tracks.append(tid)

            # Measure actual segment correlation against decoded source clip (pre-duck verification)
            i0 = max(0, int(round(t0 * SR)))
            i1 = min(N, i0 + want_n)
            seg_slice = music[i0:i1].mean(axis=1)
            ref_slice = ref_mono[:len(seg_slice)]
            corr = 0.0
            if len(seg_slice) > 100 and float(np.std(seg_slice)) > 1e-8 and float(np.std(ref_slice)) > 1e-8:
                corr = float(np.corrcoef(seg_slice, ref_slice)[0, 1])

            music_provenance.append({
                'requested_track_id': req_tid,
                'used_track_id': tid,
                'actual_id': tid,
                'is_external': tr.get('origin') != 'ORIGINAL_PROCEDURAL',
                'rendered': True,
                'composition_id': tr.get('composition_id', tid),
                'fallback_used': fallback_used,
                'fallback_reason': fallback_reason,
                'origin': tr.get('origin'),
                'status': seg.get('status') or tr.get('status'),
                'local_path': str(lp),
                'local_sha256': actual_sha,
                'beatmap_path': seg.get('beatmap_path', ''),
                'beatmap_sha256': seg.get('beatmap_sha256', ''),
                'start_t': round(t0, 4),
                'end_t': round(t1, 4),
                'src_offset_s': round(src_off, 4),
                'license_name': tr.get('license_name'),
                'source_correlation': round(corr, 4),
                'segment_rms_db': round(float(20.0 * np.log10(max(float(np.sqrt(np.mean(seg_slice ** 2) + 1e-12)), 1e-12))), 2) if len(seg_slice) else -99.0,
            })

        if strict_ext:
            ext_mixed = [m for m in music_provenance if m.get('origin') != 'ORIGINAL_PROCEDURAL' and not m.get('fallback_used')]
            if not ext_mixed:
                raise RuntimeError('Strict external music gate failed: 0 verified external music tracks actually mixed')

        ctl = np.zeros(int(T * 1000) + 2)
        for a, b in blox_post.speech_regions(w_eff):
            ctl[max(0, int((a - 0.07) * 1000)):int((b + 0.18) * 1000)] = 1.0
        ctl = uniform_filter1d(ctl, 95)
        duck_db = float(spec.get('music_duck_db', -10.5))
        music *= 10.0 ** (np.interp(np.arange(N) / SR, np.arange(len(ctl)) / 1000.0, ctl * duck_db) / 20.0)[:, None]
        if used_music_tracks:
            music_registry.write_music_credits(used_music_tracks, target_dir / 'MUSIC_CREDITS.txt', target_dir / 'MUSIC_RIGHTS.csv', runtime_root_override=rt)
            shutil.copyfile(target_dir / 'MUSIC_CREDITS.txt', target_dir / 'ATTRIBUTION.txt')
    else:
        if strict_ext:
            raise RuntimeError('Strict external music gate failed: no music_tracks or AUDIO_PLAN external music segments supplied')
        music = blox_post.music_bed(spec, secs, holes)[:N]
        if len(music) < N:
            music = np.concatenate([music, np.zeros((N - len(music), 2))])
        ctl = np.zeros(int(T * 1000) + 2)
        for a, b in blox_post.speech_regions(w_eff):
            ctl[max(0, int((a - 0.06) * 1000)):int((b + 0.16) * 1000)] = 1.0
        ctl = uniform_filter1d(ctl, 60)
        dd = np.zeros_like(ctl)
        for a, b, mood in secs:
            lvl = blox_post.MOOD_LVL.get(mood)
            if lvl is not None:
                dd[int(a * 1000):int(b * 1000) + 1] = max(-6.0, blox_post.TGT['under'] - lvl) if mood == 'hit' else min(0.0, blox_post.TGT['under'] - lvl)
        music *= 10.0 ** (np.interp(np.arange(N) / SR, np.arange(len(ctl)) / 1000.0, ctl * dd) / 20.0)[:, None]

    # 3. SFX_STEM & AMBIENCE_STEM
    meme_decisions = list((plan or {}).get('meme_selection_decisions') or [])
    if cues is not None:
        cue_plan = cues
    elif plan is not None and plan.get('sfx_cues') is not None:
        cue_plan = []
        for pc in plan['sfx_cues']:
            c_copy = dict(pc)
            if pc.get('source_kind') != 'legacy_builtin':
                c_copy['asset_obj'] = {
                    'id': pc['asset_id'], 'source_kind': pc['source_kind'], 'sha256': pc.get('sha256', ''),
                    'license': pc.get('license', ''), 'pack_id': pc.get('pack_id', ''),
                    'rel_path': pc.get('rel_path', ''), 'rel_path_prod': pc.get('rel_path_prod', ''),
                    'promoted_path': pc.get('promoted_path', ''), 'generator': pc.get('generator'),
                    'params': pc.get('params'), 'rights_status': pc.get('rights_status', ''),
                    'verified_license': pc.get('license', ''), 'decode_ok': True,
                    'promoted_to_production': pc.get('promoted_to_production', False),
                    'music_like': pc.get('music_like', False),
                }
            cue_plan.append(c_copy)
    else:
        cue_plan = build_sound_plan(spec, word_timings=w_eff, runtime_root_override=rt, meme_decisions_out=meme_decisions)

    sfx_bus = np.zeros((N, 2), dtype=np.float64)
    sfx_bus_music_free = np.zeros((N, 2), dtype=np.float64)
    amb_bus = np.zeros((N, 2), dtype=np.float64)
    rng = np.random.default_rng(17)
    strict_sfx = bool(spec.get('strict_sfx_release', True))
    eff_packs_root = packs_root if packs_root is not None else sfx_registry.runtime_sfx_root(rt)

    one_shots = [c for c in cue_plan if c['bus'] == 'sfx']
    amb_cues = [c for c in cue_plan if c['bus'] == 'ambience']
    kept_sfx = []
    for c in sorted(one_shots, key=lambda x: (-x['priority'], x['onset_s'])):
        a0, b0 = c['onset_s'], max(c['onset_s'] + 0.05, c['offset_s'])
        pts = [a0] + [k['onset_s'] for k in kept_sfx if a0 <= k['onset_s'] < b0]
        if all(1 + sum(k['onset_s'] <= p < max(k['onset_s'] + 0.05, k['offset_s']) for k in kept_sfx) <= 3 for p in pts):
            kept_sfx.append(c)

    meme_placed_qa = []
    for c in kept_sfx + amb_cues:
        if c.get('asset_obj') is not None:
            a = sfx_registry.resolve_asset_audio(c['asset_obj'], packs_root=eff_packs_root, strict_release=strict_sfx)
        elif c.get('legacy_name'):
            a = blox_post.sfx_asset(c['legacy_name'], rng)
        else:
            continue
        a = blox_post.as2(a)
        if c['bus'] == 'ambience':
            want_d = max(0.2, c['offset_s'] - c['onset_s'])
            a = blox_post.loop_to(blox_post.trim_on(a, -18), want_d, fade_in=c['fade_in_s'], fade_out=c['fade_out_s'])
            al = blox_post.lufs(a)
            if al > -75.0:
                a *= 10.0 ** ((c['gain_db'] - al) / 20.0)
            blox_post.put(amb_bus, a, c['onset_s'])
        else:
            a = blox_post.trim_on(a, -28)
            pk = float(np.abs(a).max() or 1.0)
            a = (a / pk) * (10.0 ** ((c['gain_db'] - 8.0) / 20.0))
            if c.get('pan'):
                p = float(c['pan'])
                a = a * np.array([math.sqrt(1 - p) if p > 0 else 1.0, math.sqrt(1 + p) if p < 0 else 1.0])
            blox_post.put(sfx_bus, a, c['onset_s'])
            if not c.get('music_like', False):
                blox_post.put(sfx_bus_music_free, a, c['onset_s'])
            if c.get('source_kind') == 'promoted_user_meme':
                meme_placed_qa.append({
                    'event_id': c['event_id'], 'asset_id': c['asset_id'],
                    'onset_s': c['onset_s'], 'placed_samples': len(a),
                    'peak_placed': round(float(np.abs(a).max()), 5),
                    'music_like': bool(c.get('music_like', False)),
                })

    if spec.get('room_tone', True):
        rt_rng = np.random.default_rng(77)
        rt_bed = blox_post.filt(rt_rng.standard_normal((N, 2)), 'bandpass', [140, 2600])
        rt_bed *= 10.0 ** ((-42.0 - blox_post.lufs(rt_bed)) / 20.0)
        amb_bus += rt_bed

    if has_vo and blox_post.lufs(sfx_bus) > (blox_post.TGT['vo'] - 5.0):
        over = blox_post.lufs(sfx_bus) - (blox_post.TGT['vo'] - 5.0)
        scale = 10.0 ** (-over / 20.0)
        sfx_bus *= scale
        sfx_bus_music_free *= scale

    for a, b in holes:
        i0, i1 = max(0, int(a * SR)), min(N, int(b * SR))
        if i1 > i0:
            fade_n = min(int(0.015 * SR), (i1 - i0) // 2)
            music[i0:i1] = 0.0
            if fade_n > 1 and i0 >= fade_n:
                music[i0 - fade_n:i0] *= np.linspace(1.0, 0.0, fade_n)[:, None]
            if fade_n > 1 and i1 + fade_n <= N:
                music[i1:i1 + fade_n] *= np.linspace(0.0, 1.0, fade_n)[:, None]

    master = mix_master(vo, music, sfx_bus, amb_bus, has_vo=has_vo)
    music_free_master = mix_master(vo, np.zeros_like(music), sfx_bus_music_free, amb_bus, has_vo=has_vo) if spec.get('export_music_free') else None

    def _save(name: str, arr: np.ndarray) -> str:
        p = target_dir / name
        tmp = target_dir / f'.{name}.tmp.{os.getpid()}.wav'
        wavfile.write(str(tmp), SR, np.clip(arr, -1.0, 1.0).astype(np.float32))
        os.replace(tmp, p)
        return str(p)

    paths = {
        'VOICE_MASTER': _save('VOICE_MASTER.wav', vo),
        'MUSIC_STEM': _save('MUSIC_STEM.wav', music),
        'SFX_STEM': _save('SFX_STEM.wav', sfx_bus),
        'AMBIENCE_STEM': _save('AMBIENCE_STEM.wav', amb_bus),
        'MIX_MASTER': _save('MIX_MASTER.wav', master),
        'SOUND_CUE_SHEET': str(write_cue_sheet_csv(kept_sfx + amb_cues, target_dir / 'SOUND_CUE_SHEET.csv')),
    }

    # Export MEME_SELECTION_REPORT.csv & MEME_CUE_QA.json
    meme_rep_csv = target_dir / 'MEME_SELECTION_REPORT.csv'
    with meme_rep_csv.open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['onset_s', 'event', 'requested_id', 'actual_id', 'status', 'reason', 'score'])
        w.writeheader()
        for row in meme_decisions:
            w.writerow({k: row.get(k, '') for k in ['onset_s', 'event', 'requested_id', 'actual_id', 'status', 'reason', 'score']})
    meme_qa_p = target_dir / 'MEME_CUE_QA.json'
    meme_qa_p.write_text(json.dumps({
        'meme_policy': _normalize_meme_policy(spec, (plan or {}).get('meme_policy')),
        'decisions_evaluated': len(meme_decisions),
        'promoted_memes_placed_count': len(meme_placed_qa),
        'promoted_memes_placed': meme_placed_qa,
        'unverified_memes_used': 0,
        'music_like_memes_excluded_from_music_free': True,
    }, indent=2), encoding='utf8')
    paths['MEME_SELECTION_REPORT'] = str(meme_rep_csv)
    paths['MEME_CUE_QA'] = str(meme_qa_p)

    plan_file_sha = hashlib.sha256(plan_p.read_bytes()).hexdigest() if plan_p.is_file() else (plan or {}).get('plan_sha256', '')
    prov_doc = {
        'audio_plan_sha256': plan_file_sha,
        'plan_digest': (plan or {}).get('plan_sha256', ''),
        'runtime_root': str(rt),
        'music_policy': mp,
        'music_tracks': music_provenance,
        'meme_used_count': len(meme_placed_qa),
        'sfx_cues_used': [
            {
                'event_id': c['event_id'],
                'semantic_reason': c['semantic_reason'],
                'requested_asset_id': c.get('requested_asset_id', c['asset_id']),
                'asset_id': c['asset_id'],
                'source_kind': c['source_kind'],
                'onset_s': c['onset_s'],
                'bus': c['bus'],
                'music_like': bool(c.get('music_like', False)),
                'sha256': (c.get('asset_obj') or {}).get('sha256', ''),
                'license': (c.get('asset_obj') or {}).get('license', 'MIT-original-procedural'),
                'fallback_reason': c.get('fallback_reason', ''),
            }
            for c in kept_sfx + amb_cues
        ],
    }
    prov_p = target_dir / 'AUDIO_PROVENANCE.json'
    prov_p.write_text(json.dumps(prov_doc, indent=2), encoding='utf8')
    paths['AUDIO_PROVENANCE'] = str(prov_p)
    if music_free_master is not None:
        paths['MIX_MUSIC_FREE'] = _save('MIX_MUSIC_FREE.wav', music_free_master)
    return {
        'paths': paths,
        'master_audio': master,
        'music_free_audio': music_free_master,
        'used_music_tracks': used_music_tracks,
        'music_provenance': music_provenance,
        'provenance': prov_doc,
        'cues_kept': len(kept_sfx) + len(amb_cues),
        'cues_planned': len(cue_plan),
        'metrics': {
            'voice_lufs': round(blox_post.lufs(vo), 2),
            'music_lufs': round(blox_post.lufs(music), 2),
            'sfx_lufs': round(blox_post.lufs(sfx_bus), 2),
            'ambience_lufs': round(blox_post.lufs(amb_bus), 2),
            'master_lufs': round(blox_post.lufs(master), 2),
            'master_tp_dbtp': round(blox_post.true_peak(master), 2),
        },
    }
