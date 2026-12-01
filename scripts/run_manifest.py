#!/usr/bin/env python3
"""Versioned production run manifest, immutable render/audio keys, atomic I/O,
and strict image/media validation for unified `roblox-animation` (A0-A2 gate).
"""
import hashlib
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from PIL import Image
import sys as _sys

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SCRIPTS_DIR))
import runtime_paths

SCHEMA_VERSION = '1.2'
MANIFEST_FILENAME = 'render_manifest.json'
AUDIO_MANIFEST_FILENAME = 'audio_manifest.json'

# Files that directly govern 3D Blender scene compilation and frame rendering.
# Changes to post-processing/captions/audio QA alone do NOT invalidate 3D shot caches.
_RENDER_ENGINE_RELPATHS = (
    'kit/blox/compile.py',
    'kit/blox/chars.py',
    'kit/blox/sets.py',
    'kit/blox/anim_fx.py',
    'kit/blox/attachments.py',
    'kit/blox/render_worker.py',
    'scripts/world_director.py',
    'scripts/world_preflight.py',
)


def compute_render_engine_sha256(repo_root=None) -> str:
    """Narrow content hash of ONLY 3D render/compile-affecting engine files (R3.R2.A6)."""
    root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    paths = [root / rel for rel in _RENDER_ENGINE_RELPATHS]
    world_dir = root / 'kit' / 'blox' / 'world'
    if world_dir.is_dir():
        paths.extend(sorted(world_dir.rglob('*.py')))
    seen = set()
    for p in sorted(paths, key=lambda x: str(x).lower()):
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode('utf8') + b'\0')
        h.update(p.read_bytes() + b'\0')
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_hash(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf8')
    return sha256_bytes(payload)


def write_atomic_json(path, payload) -> None:
    runtime_paths.write_atomic_json(Path(path), payload, indent=2, sort_keys=True)


def validate_jpeg_file(path, expected_dims=None):
    """Full JPEG decode + dimension validation (rejects truncated/corrupt >1KB JPEGs)."""
    p = Path(path)
    if not p.is_file():
        return False, 'missing'
    try:
        sz = p.stat().st_size
        if sz < 128:
            return False, f'too_small({sz}B)'
        with open(p, 'rb') as fh:
            head = fh.read(2)
            fh.seek(max(0, sz - 2))
            tail = fh.read(2)
        if head != b'\xff\xd8' or tail != b'\xff\xd9':
            return False, 'truncated_jpeg_markers'
        with Image.open(p) as im:
            im.load()
            dims = im.size
            if im.format not in ('JPEG', 'MPO'):
                return False, f'unexpected_format({im.format})'
            if expected_dims is not None and tuple(dims) != tuple(expected_dims):
                return False, f'dim_mismatch({dims}!={tuple(expected_dims)})'
        return True, dims
    except Exception as exc:
        return False, f'decode_error({exc.__class__.__name__}: {exc})'


def _blender_version_str(blender_bin):
    if not blender_bin or not os.path.exists(blender_bin):
        return 'unknown'
    try:
        out = subprocess.check_output([blender_bin, '--version'], text=True, stderr=subprocess.STDOUT, timeout=10)
        return out.splitlines()[0].strip()
    except Exception:
        return 'unknown'


def compute_render_key(project_dir, engine_sha256, settings=None, blender_bin=None):
    """Deterministic render identity covering source, scene.blend, timed.json, and settings."""
    proj = Path(project_dir).resolve()
    blend_p = proj / 'scene.blend'
    timed_p = proj / 'timed.json'
    words_p = proj / 'words.json'
    vt_p = proj / 'voice_timing.json'
    wplan_p = proj / 'WORLD_PLAN.json'
    wman_p = proj / 'WORLD_ASSET_MANIFEST.json'
    payload = {
        'schema_version': SCHEMA_VERSION,
        'engine_sha256': engine_sha256,
        'scene_blend_sha256': sha256_file(blend_p) if blend_p.is_file() else None,
        'timed_json_sha256': sha256_file(timed_p) if timed_p.is_file() else None,
        'words_json_sha256': sha256_file(words_p) if words_p.is_file() else None,
        'settings': settings or {},
        'blender_version': _blender_version_str(blender_bin),
    }
    if vt_p.is_file():
        payload['voice_timing_json_sha256'] = sha256_file(vt_p)
    if wplan_p.is_file():
        payload['world_plan_sha256'] = sha256_file(wplan_p)
    if wman_p.is_file():
        payload['world_asset_manifest_sha256'] = sha256_file(wman_p)
    return canonical_json_hash(payload), payload


def _canonical_world_hash(spec: dict):
    """Return canonical world hash ignoring volatile timestamps like WORLD_PLAN.created_utc."""
    world = spec.get('world')
    if not world:
        return None
    try:
        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root) not in _sys.path:
            _sys.path.insert(0, str(repo_root))
        from kit.blox.world.world_schema import compute_world_plan_hash
        return compute_world_plan_hash(world)
    except Exception:
        return canonical_json_hash(world)


def _load_voice_words(proj: Path) -> list:
    """Load speaker-attributed voice_timing.json (preferred by compile.py) or words.json."""
    for fn in ('voice_timing.json', 'words.json'):
        p = proj / fn
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding='utf8'))
                if isinstance(data, list):
                    return data
            except Exception:
                pass
    return []


def _slice_words_for_interval(words_data: list, t0: float, t1: float) -> list:
    out = []
    for item in words_data:
        if isinstance(item, dict):
            s = float(item.get('start', item.get('s', 0.0)))
            e = float(item.get('end', item.get('e', s)))
            if e >= t0 - 0.05 and s <= t1 + 0.05:
                out.append({
                    'word': str(item.get('word', item.get('w', ''))),
                    'start': round(s, 4),
                    'end': round(e, 4),
                    'speaker': item.get('speaker'),
                })
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            s, e = float(item[1]), float(item[2])
            if e >= t0 - 0.05 and s <= t1 + 0.05:
                out.append([str(item[0]), round(s, 4), round(e, 4)])
    return out


def compute_global_render_key(project_dir, settings=None, blender_bin=None, repo_root=None):
    """Layered global 3D scene dependency key (R3.R2.A6).

    Captures EVERY cross-shot coupling in compile.py:
      - Narrow 3D render/compile engine file hash (excludes post/captions/audio QA)
      - Blender version + platform/backend identity (prevents unverified cross-host reuse)
      - Render settings (aspect, resolution, res_percent, samples, fps, expected_dims, style)
      - Global story geometry/state: seed, cast, crowd, places, things, anim_props, world_rules,
        canonical world plan hash (ignoring created_utc), ordered unique set list (`_used`),
        RBX_DISABLE_SHOT_REPAIR, and global blink coupling signature (`CUTF` + `faceAt`).
    """
    proj = Path(project_dir).resolve()
    timed_p = proj / 'timed.json'
    sp = json.loads(timed_p.read_text(encoding='utf8')) if timed_p.is_file() else {}
    fps = int(sp.get('fps', 30))
    shots = list(sp.get('shots') or [])

    # Ordered unique set list governs ORIG[nm] = (i*400, 0, 0) in compile.py!
    used_sets = []
    for sh in shots:
        sn = sh.get('set')
        if sn and sn not in used_sets:
            used_sets.append(sn)

    # Global blink coupling: compile.py computes BLINK[nm] from all CUTF + all actor faceAt
    cutf = [int(round(float(s.get('t0', 0.0)) * fps)) for s in shots]
    if shots:
        cutf.append(int(round(float(sp.get('dur', shots[-1].get('t1', 0.0))) * fps)))
    global_face_at = [
        [
            {'who': a.get('who'), 'faceAt': a.get('faceAt')}
            for a in (s.get('actors') or [])
            if a.get('faceAt')
        ]
        for s in shots
    ]

    # Strip visual-only post keys (captions, branding) from 3D render settings
    eff_settings = dict(settings or {})
    for post_only in ('captions', 'caption_style', 'caption_keywords', 'branding'):
        eff_settings.pop(post_only, None)

    import platform as _plat
    payload = {
        'schema_version': SCHEMA_VERSION,
        'render_engine_sha256': compute_render_engine_sha256(repo_root),
        'blender_version': _blender_version_str(blender_bin),
        'host_platform': f'{_plat.system()}-{_plat.machine()}',
        'settings': eff_settings,
        'style': sp.get('style'),
        'seed': int(sp.get('seed', 0)),
        'fps': fps,
        'cast': sp.get('cast'),
        'crowd': sp.get('crowd'),
        'places': sp.get('places'),
        'things': sp.get('things'),
        'anim_props': sp.get('anim_props'),
        'world_rules': sp.get('world_rules'),
        'world_plan_canonical_hash': _canonical_world_hash(sp),
        'used_sets_order': used_sets,
        'cut_frames': cutf,
        'global_face_at': global_face_at,
        'disable_shot_repair': os.environ.get('RBX_DISABLE_SHOT_REPAIR', '0'),
    }
    return canonical_json_hash(payload), payload


def compute_shot_render_keys(project_dir, settings=None, blender_bin=None, repo_root=None):
    """Compute exact per-shot dependency keys `[f_start, f_end)` with fail-closed closure (R3.R2.A6/A7).

    A shot's frames are reusable ONLY when:
      1. `global_render_key` is identical (same world, cast, set order, cuts, settings, Blender, host)
      2. Shot index, exact absolute frame interval `[f_start, f_end)`, `t0`, `t1`, normalized visual
         shot spec (ignoring audio-only fields `sfx`/`silence`/`music`), overlapping lip-sync words,
         and overlapping world events are ALL byte-for-byte identical.
    """
    proj = Path(project_dir).resolve()
    timed_p = proj / 'timed.json'
    if not timed_p.is_file():
        return None, {}, []
    sp = json.loads(timed_p.read_text(encoding='utf8'))
    fps = int(sp.get('fps', 30))
    dur = float(sp.get('dur', 0.0))
    total_frames = int(round(dur * fps)) if dur > 0 else 0
    shots = list(sp.get('shots') or [])
    words_data = _load_voice_words(proj)
    world_events = list((sp.get('world') or {}).get('world_events') or [])

    g_key, g_payload = compute_global_render_key(proj, settings=settings, blender_bin=blender_bin, repo_root=repo_root)
    cutf = [int(round(float(s.get('t0', 0.0)) * fps)) for s in shots]
    if shots:
        import math as _m
        cutf.append(max(total_frames, int(_m.ceil(dur * fps))))

    shot_entries = []
    for si, sh in enumerate(shots):
        f0 = cutf[si]
        f1 = cutf[si + 1] if si + 1 < len(cutf) else total_frames
        t0 = float(sh.get('t0', f0 / float(fps)))
        t1 = float(sh.get('t1', f1 / float(fps)))
        # Exclude purely post/audio fields that cannot affect 3D Blender pixels
        # (keep 'speaker' because camera_truth/shot_repair reads it for dialogue hair-occlusion checks)
        vis_shot = {
            k: v for k, v in sh.items()
            if k not in ('sfx', 'silence', 'music', 'music_mood', 'text', 'voice')
        }
        # Any active or previously triggered world_event up through t1 can affect scene state!
        active_events = [
            ev for ev in world_events
            if float(ev.get('t0', 0.0)) <= t1 + 0.05
        ]
        words_slice = _slice_words_for_interval(words_data, t0, t1)
        shot_payload = {
            'schema_version': SCHEMA_VERSION,
            'global_render_key': g_key,
            'shot_idx': si,
            'frame_start': f0,
            'frame_end': f1,
            't0': round(t0, 4),
            't1': round(t1, 4),
            'visual_shot': vis_shot,
            'words_slice': words_slice,
            'world_events_prefix': active_events,
        }
        s_key = canonical_json_hash(shot_payload)
        shot_entries.append({
            'shot_id': f'shot_{si:03d}',
            'shot_idx': si,
            'frame_start': f0,
            'frame_end': f1,
            'frame_count': max(0, f1 - f0),
            't0': round(t0, 4),
            't1': round(t1, 4),
            'shot_key': s_key,
            'global_render_key': g_key,
            'dependencies': {
                'global_render_key': g_key,
                'words_count': len(words_slice),
                'world_events_count': len(active_events),
                'actors': [a.get('who') for a in (sh.get('actors') or []) if isinstance(a, dict)],
                'cam_mode': (sh.get('world_cam') or {}).get('mode') or sh.get('cam'),
            },
        })
    return g_key, g_payload, shot_entries


def compute_composite_key(project_dir, engine_sha256, settings=None):
    """Independent key for visual compositing (captions, fonts, branding overlays) decoupled from 3D & audio mix."""
    proj = Path(project_dir).resolve()
    timed_p = proj / 'timed.json'
    words_p = proj / 'words.json'
    vt_p = proj / 'voice_timing.json'
    comp_spec = {}
    if timed_p.is_file():
        sp = json.loads(timed_p.read_text(encoding='utf8'))
        comp_spec = {
            'dur': sp.get('dur'),
            'fps': sp.get('fps', 30),
            'branding': sp.get('branding'),
            'captions': sp.get('captions'),
            'caption_style': sp.get('caption_style'),
            'caption_keywords': sp.get('caption_keywords'),
            'caption_alert_keywords': sp.get('caption_alert_keywords'),
            'caption_font_px': sp.get('caption_font_px'),
            'keys': sp.get('keys'),
            'shot_texts': [
                {'t0': s.get('t0'), 't1': s.get('t1'), 'text': s.get('text'), 'speaker': s.get('speaker')}
                for s in (sp.get('shots') or [])
            ],
        }
    eff_settings = {
        k: v for k, v in (settings or {}).items()
        if k in ('captions', 'caption_style', 'branding', 'aspect', 'res_percent', 'expected_dims')
    }
    payload = {
        'schema_version': SCHEMA_VERSION,
        'engine_sha256': engine_sha256,
        'comp_spec_hash': canonical_json_hash(comp_spec),
        'words_json_sha256': sha256_file(words_p) if words_p.is_file() else None,
        'voice_timing_json_sha256': sha256_file(vt_p) if vt_p.is_file() else None,
        'settings': eff_settings,
    }
    return canonical_json_hash(payload), payload


def compute_audio_key(project_dir, engine_sha256, settings=None):
    """Separate audio dependency key so voice/SFX changes do not invalidate 3D frames,
    and visual-only caption changes do not unnecessarily invalidate mix.wav (R3.R2.A6)."""
    proj = Path(project_dir).resolve()
    timed_p = proj / 'timed.json'
    vo_p = proj / 'vo.wav'
    words_p = proj / 'words.json'
    vt_p = proj / 'voice_timing.json'
    audio_spec = {}
    if timed_p.is_file():
        sp = json.loads(timed_p.read_text(encoding='utf8'))
        audio_spec = {
            'dur': sp.get('dur'),
            'fps': sp.get('fps', 30),
            'music': sp.get('music'),
            'music_policy': sp.get('music_policy'),
            'music_tracks': sp.get('music_tracks'),
            'music_gaps': sp.get('music_gaps'),
            'music_duck_db': sp.get('music_duck_db'),
            'strict_external_music': sp.get('strict_external_music'),
            'export_music_free': sp.get('export_music_free'),
            'use_sound_director': sp.get('use_sound_director'),
            'audio_cues': sp.get('audio_cues'),
            'export_stems': sp.get('export_stems'),
            'world_rules': sp.get('world_rules'),
            'auto_rule_sfx': sp.get('auto_rule_sfx'),
            'strict_sfx_release': sp.get('strict_sfx_release'),
            'meme_policy': sp.get('meme_policy'),
            'preferred_pack_ids': sp.get('preferred_pack_ids'),
            'excluded_sfx_ids': sp.get('excluded_sfx_ids'),
            'explicit_sfx_id': sp.get('explicit_sfx_id'),
            'room_tone': sp.get('room_tone', True),
            'auto_holes': sp.get('auto_holes', False),
            'branding': sp.get('branding'),  # affects +0.6s end-card audio tail!
            'shots_audio': [
                {
                    't0': s.get('t0'), 't1': s.get('t1'), 'sfx': s.get('sfx'),
                    'silence': s.get('silence'), 'weather': s.get('weather'),
                    'mood': s.get('mood'), 'flash': s.get('flash'),
                    'actor_motion': [
                        {'who': a.get('who'), 'at': a.get('at'), 'walkTo': a.get('walkTo'), 'anim': a.get('anim'), 'fx': a.get('fx')}
                        for a in (s.get('actors') or []) if isinstance(a, dict)
                    ],
                }
                for s in sp.get('shots', [])
            ],
        }
    plan_p = proj / 'AUDIO_PLAN.json'
    # Decouple visual-only caption keys out of audio_key settings (preserve branding which adds 0.6s audio tail!)
    eff_settings = {
        k: v for k, v in (settings or {}).items()
        if k not in ('captions', 'caption_style', 'caption_keywords')
    }
    payload = {
        'schema_version': SCHEMA_VERSION,
        'engine_sha256': engine_sha256,
        'audio_spec_hash': canonical_json_hash(audio_spec),
        'audio_plan_sha256': sha256_file(plan_p) if plan_p.is_file() else None,
        'vo_wav_sha256': sha256_file(vo_p) if vo_p.is_file() else None,
        'words_json_sha256': sha256_file(words_p) if words_p.is_file() else None,
        'voice_timing_json_sha256': sha256_file(vt_p) if vt_p.is_file() else None,
        'settings': eff_settings,
    }
    return canonical_json_hash(payload), payload


def compute_stage_cache_keys(project_dir, engine_sha256, settings=None, blender_bin=None):
    """Return granular independent cache keys for terrain, 3D global/shot render, audio, and composite stages (R3.R1.A8 + R3.R2.A6)."""
    proj = Path(project_dir).resolve()
    timed_p = proj / 'timed.json'
    terrain_key = None
    if timed_p.is_file():
        sp = json.loads(timed_p.read_text(encoding='utf8'))
        if sp.get('world'):
            repo_root = Path(__file__).resolve().parents[1]
            if str(repo_root) not in _sys.path:
                _sys.path.insert(0, str(repo_root))
            from kit.blox.world.terrain_adapter import compute_terrain_cache_key
            terrain_key = compute_terrain_cache_key(sp['world'])['cache_key']
    rk, _ = compute_render_key(proj, engine_sha256, settings=settings, blender_bin=blender_bin)
    ak, _ = compute_audio_key(proj, engine_sha256, settings=settings)
    ck, _ = compute_composite_key(proj, engine_sha256, settings=settings)
    gk, _, shot_entries = compute_shot_render_keys(proj, settings=settings, blender_bin=blender_bin)
    return {
        'terrain_cache_key': terrain_key,
        'render_key': rk,
        'global_render_key': gk,
        'shot_keys': {e['shot_id']: e['shot_key'] for e in shot_entries},
        'audio_key': ak,
        'composite_key': ck,
    }


def build_manifest(project_dir, engine_info_dict, render_key, render_inputs, expected_frames,
                   expected_dims, out_subdir='frames', workers=1, seed=0):
    return {
        'schema_version': SCHEMA_VERSION,
        'run_uuid': str(uuid.uuid4()),
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'project_name': Path(project_dir).resolve().name,
        'out_subdir': out_subdir,
        'render_key': render_key,
        'render_inputs': render_inputs,
        'expected_frames': int(expected_frames),
        'expected_dims': list(expected_dims) if expected_dims else None,
        'workers': int(workers),
        'seed': int(seed),
        'engine': {
            'agent_adapter': engine_info_dict.get('agent_adapter'),
            'git_branch': engine_info_dict.get('git_branch'),
            'git_commit': engine_info_dict.get('git_commit'),
            'git_dirty': engine_info_dict.get('git_dirty'),
            'engine_sha256': engine_info_dict.get('engine_sha256'),
            'python_version': engine_info_dict.get('python_version'),
        },
    }


def load_manifest(project_dir, filename=MANIFEST_FILENAME):
    p = Path(project_dir).resolve() / filename
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding='utf8'))
    except Exception:
        return None


def probe_decoded_frame_count(mp4_path, ffprobe_bin=None, ffmpeg_bin=None):
    """Measure exact decoded video frame count via ffprobe -count_frames (fallback: ffmpeg null decode)."""
    ffprobe = ffprobe_bin or shutil.which('ffprobe') or 'ffprobe'
    ffmpeg = ffmpeg_bin or shutil.which('ffmpeg') or 'ffmpeg'
    try:
        out = subprocess.check_output(
            [
                ffprobe, '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                '-show_entries', 'stream=nb_read_frames,nb_frames,codec_name,pix_fmt,width,height,r_frame_rate',
                '-of', 'json', str(mp4_path),
            ],
            text=True,
            timeout=60,
        )
        data = json.loads(out)
        streams = data.get('streams') or []
        if streams:
            st = streams[0]
            raw = st.get('nb_read_frames') or st.get('nb_frames')
            if raw is not None and str(raw).isdigit():
                return int(raw), 'ffprobe_count_frames', st
    except Exception:
        pass
    # Fallback: actual FFmpeg frame count via null muxer
    try:
        r = subprocess.run(
            [ffmpeg, '-v', 'info', '-i', str(mp4_path), '-map', '0:v:0', '-f', 'null', '-'],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if r.returncode == 0:
            import re
            matches = re.findall(r'frame=\s*(\d+)', r.stderr)
            if matches:
                return int(matches[-1]), 'ffmpeg_decode_count', {}
    except Exception:
        pass
    return None, 'unmeasurable', {}
