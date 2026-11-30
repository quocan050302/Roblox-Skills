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

SCHEMA_VERSION = '1.1'
MANIFEST_FILENAME = 'render_manifest.json'
AUDIO_MANIFEST_FILENAME = 'audio_manifest.json'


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
    if wplan_p.is_file():
        payload['world_plan_sha256'] = sha256_file(wplan_p)
    if wman_p.is_file():
        payload['world_asset_manifest_sha256'] = sha256_file(wman_p)
    return canonical_json_hash(payload), payload


def compute_audio_key(project_dir, engine_sha256, settings=None):
    """Separate audio dependency key so voice/SFX changes do not invalidate 3D frames unnecessarily."""
    proj = Path(project_dir).resolve()
    timed_p = proj / 'timed.json'
    vo_p = proj / 'vo.wav'
    words_p = proj / 'words.json'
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
            'meme_policy': sp.get('meme_policy'),
            'preferred_pack_ids': sp.get('preferred_pack_ids'),
            'excluded_sfx_ids': sp.get('excluded_sfx_ids'),
            'explicit_sfx_id': sp.get('explicit_sfx_id'),
            'room_tone': sp.get('room_tone', True),
            'auto_holes': sp.get('auto_holes', False),
            'branding': sp.get('branding'),
            'captions': sp.get('captions'),
            'caption_style': sp.get('caption_style'),
            'caption_keywords': sp.get('caption_keywords'),
            'shots_sfx': [
                {'t0': s.get('t0'), 't1': s.get('t1'), 'sfx': s.get('sfx'), 'silence': s.get('silence')}
                for s in sp.get('shots', [])
            ],
        }
    plan_p = proj / 'AUDIO_PLAN.json'
    payload = {
        'schema_version': SCHEMA_VERSION,
        'engine_sha256': engine_sha256,
        'audio_spec_hash': canonical_json_hash(audio_spec),
        'audio_plan_sha256': sha256_file(plan_p) if plan_p.is_file() else None,
        'vo_wav_sha256': sha256_file(vo_p) if vo_p.is_file() else None,
        'words_json_sha256': sha256_file(words_p) if words_p.is_file() else None,
        'settings': settings or {},
    }
    return canonical_json_hash(payload), payload


def compute_stage_cache_keys(project_dir, engine_sha256, settings=None, blender_bin=None):
    """Return granular independent cache keys for terrain, 3D render, and audio stages (R3.R1.A8)."""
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
    return {
        'terrain_cache_key': terrain_key,
        'render_key': rk,
        'audio_key': ak,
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
