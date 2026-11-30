#!/usr/bin/env python3
"""Cinematic SFX Registry, License-Verified Pack Importer & Acoustic Deduplicator (Stage A7).

Provides:
  - import_pack(manifest)
  - validate_asset(path)
  - find_sfx(event, tags=None, emotion=None, duration=None, category=None, seed=0, catalog=None)
  - generate_variant(seed, parameters)
  - build_catalog(packs_root, catalog_out=None, license_manifest_out=None)

Safety & Honesty Rules:
  - Strictly enforces license allowlist (CC0-1.0 / MIT-original-procedural); rejects NC/unknown/unverified packs.
  - Safe zip extraction rejecting path traversal (`..`, absolute paths, symlink escapes).
  - Decodes every asset to verify audio integrity, measures duration, onset, LUFS, and peak.
  - Deduplicates exact SHA-256 and perceptual spectral fingerprints; reports skipped duplicates honestly.
  - Large third-party WAV packs live in `${BLOX_RUNTIME_ROOT:-~/.local/share/roblox-animation-runtime}/sfx_packs/`
    (never committed to public Git); Git tracks only lightweight catalog schemas, manifests, and procedural code.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for p in (str(HERE), str(REPO_ROOT / 'kit')):
    if p not in sys.path:
        sys.path.insert(0, p)

from audio.procedural import generators as proc_gen
import runtime_paths

SR = 48000
FFMPEG = os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg'
DEFAULT_CATALOG_PATH = REPO_ROOT / 'kit' / 'audio' / 'sfx' / 'catalog.json'
DEFAULT_PACKS_MANIFEST_PATH = REPO_ROOT / 'kit' / 'audio' / 'manifests' / 'sfx_packs_manifest.json'
RUNTIME_SFX_ROOT = runtime_paths.resolve_runtime_root() / 'sfx_packs'

ALLOWED_LICENSES = {
    'CC0-1.0',
    'CC0',
    'MIT-original-procedural',
    'MIT-synthesized-royalty-free',
    'PUBLIC-DOMAIN',
}

CATEGORIES = [
    'comedy_reaction',
    'cinematic_impacts',
    'transitions_whoosh',
    'magic_transform',
    'mystery_suspense',
    'emotional_reveal',
    'footsteps_foley',
    'weather_env',
    'countdown_ui',
    'ambient_stingers',
]

# Deterministic keyword -> category classifier for imported CC0 packs
_CAT_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ('countdown_ui', ('tick', 'clock', 'timer', 'countdown', 'beep', 'click', 'switch', 'toggle', 'button', 'ui', 'interface', 'select', 'confirm', 'cancel', 'cursor', 'menu', 'alarm', 'beep', 'notify', 'notification', 'blop', 'blip', 'digital', 'computer', 'type', 'keyboard', 'phone', 'ping', 'beep', 'hover', 'scroll', 'tab', 'minimize', 'maximize', 'open_0', 'close_0', 'drop_0', 'bong', 'pluck', 'tick_')),
    ('weather_env', ('rain', 'thunder', 'storm', 'wind', 'weather', 'water', 'splash', 'drip', 'river', 'ocean', 'wave', 'forest', 'bird', 'cricket', 'night', 'city', 'traffic', 'crowd', 'ambien', 'room_tone', 'fire', 'crackle', 'leaves', 'snow', 'stream', 'puddle')),
    ('footsteps_foley', ('footstep', 'step', 'walk', 'run', 'boot', 'shoe', 'cloth', 'fabric', 'rustle', 'bench', 'chair', 'creak', 'door', 'latch', 'handle', 'lock', 'key', 'zipper', 'paper', 'book', 'page', 'drawer', 'cup', 'glass', 'ceramic', 'wood_creak', 'scrape', 'rub', 'belt', 'bag', 'backpack', 'chair', 'floor', 'carpet', 'gravel', 'grass', 'tile', 'metal_rattle', 'handle', 'chop', 'knife', 'eat', 'drink', 'pour', 'foley', 'equip', 'armor', 'inventory', 'belt', 'book')),
    ('magic_transform', ('magic', 'spell', 'shimmer', 'sparkle', 'dissolve', 'glow', 'portal', 'teleport', 'heal', 'transform', 'fairy', 'crystal', 'chime', 'coin', 'gold', 'treasure', 'powerup', 'power_up', 'powerdown', 'laser', 'zap', 'electric', 'energy', 'shield', 'buff', 'enchant', 'aura', 'warp', 'phaser', 'sci', 'synth', 'space', 'beam', 'ethereal')),
    ('transitions_whoosh', ('whoosh', 'woosh', 'swoosh', 'swish', 'swipe', 'passby', 'pass_by', 'flyby', 'whip', 'air', 'sweep', 'slide', 'transition', 'zip', 'fly', 'wind_gust', 'slash')),
    ('cinematic_impacts', ('impact', 'hit', 'boom', 'slam', 'thud', 'punch', 'kick', 'crash', 'smash', 'explosion', 'explode', 'bang', 'bash', 'stomp', 'drop', 'heavy', 'metal_hit', 'wood_hit', 'stone', 'rock', 'glass_break', 'shatter', 'break', 'knock', 'punch', 'slap', 'collision', 'bump', 'fall', 'body', 'drum', 'taiko', 'sub_drop')),
    ('mystery_suspense', ('suspense', 'mystery', 'heartbeat', 'heart', 'pulse', 'tension', 'riser', 'rise', 'drone', 'eerie', 'creepy', 'dark', 'ominous', 'ghost', 'haunt', 'horror', 'whisper', 'breath', 'growl', 'rumble', 'swell', 'reverse', 'sub', 'scary', 'tense', 'warning', 'siren')),
    ('emotional_reveal', ('reveal', 'warm', 'piano', 'harp', 'soft_bell', 'hopeful', 'relief', 'angel', 'heaven', 'peace', 'calm', 'gentle', 'melody', 'bright_chord', 'smile', 'sweet', 'tender', 'triumph', 'victory', 'fanfare', 'success', 'level_up', 'achieve', 'reward', 'win')),
    ('comedy_reaction', ('comedy', 'comic', 'cartoon', 'boing', 'pop', 'squeak', 'honk', 'quack', 'fart', 'burp', 'slide_whistle', 'whistle', 'rimshot', 'scratch', 'glitch', 'error', 'fail', 'wrong', 'buzzer', 'bonk', 'zing', 'funny', 'gasp', 'laugh', 'gulp', 'cough', 'sneeze', 'yip', 'bark', 'meow', 'spring', 'wobble', 'blooper', 'jingle', 'lose', 'pep')),
    ('ambient_stingers', ('stinger', 'sting', 'chord', 'pad', 'atmos', 'tone', 'hum', 'buzz', 'bell', 'gong', 'cymbal', 'swell', 'hit_tail', 'note', 'music', 'loop', 'bed', 'accent', 'braam', 'horn', 'brass', 'string')),
]


def classify_sfx(name: str, tags: Optional[List[str]] = None, source_cat: str = '') -> str:
    blob = ' '.join([str(name), str(source_cat), ' '.join(tags or [])]).lower().replace('-', '_')
    for cat, kws in _CAT_RULES:
        if any(kw in blob for kw in kws):
            return cat
    return 'ambient_stingers'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    max_members: int = 5000,
    max_expanded_bytes: int = 512 * 1024 * 1024,
) -> List[Path]:
    """Extract zip safely, rejecting traversal, absolute/reserved names, symlinks, bombs, and case collisions."""
    dest = dest_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    extracted = []
    seen_casefold = set()
    total_bytes = 0
    with zipfile.ZipFile(zip_path, 'r') as zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            raise ValueError(f'Zip member cap exceeded: {len(infos)} > {max_members}')
        for info in infos:
            name = info.filename
            if info.flag_bits & 0x1:
                raise ValueError(f'Encrypted zip entry rejected: {name}')
            runtime_paths.validate_relative_segment(name, reject_reserved_windows=True)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f'Symlink entry in zip rejected: {name}')
            if mode in (0o020000, 0o060000, 0o010000):
                raise ValueError(f'Device/FIFO entry in zip rejected: {name}')
            cf = name.replace('\\', '/').rstrip('/').casefold()
            if cf in seen_casefold:
                raise ValueError(f'Duplicate/casefold-colliding zip entry rejected: {name}')
            seen_casefold.add(cf)
            total_bytes += int(info.file_size)
            if total_bytes > max_expanded_bytes:
                raise ValueError(f'Zip expanded byte cap exceeded: {total_bytes} > {max_expanded_bytes}')
            target = runtime_paths.ensure_within(dest / name, dest, reject_reserved_windows=True)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, 'r') as src, target.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(target)
    return extracted


def decode_audio_48k(path: Path, strict_xerror: bool = False) -> Tuple[np.ndarray, int]:
    """Decode WAV/OGG/FLAC/MP3 to stereo float64 @ 48 kHz using scipy (fast WAV) or ffmpeg fallback.

    When `strict_xerror=True`, always decodes through `ffmpeg -v error -xerror` and fails if stderr is non-empty.
    """
    if not strict_xerror and path.suffix.lower() == '.wav':
        try:
            sr, raw = wavfile.read(str(path))
            if raw.dtype == np.int16:
                a = raw.astype(np.float64) / 32768.0
            elif raw.dtype == np.int32:
                a = raw.astype(np.float64) / 2147483648.0
            elif raw.dtype == np.uint8:
                a = (raw.astype(np.float64) - 128.0) / 128.0
            else:
                a = raw.astype(np.float64)
            if a.ndim == 1:
                a = np.stack([a, a], axis=1)
            elif a.shape[1] > 2:
                a = a[:, :2]
            if sr == SR:
                return a, int(sr)
        except Exception:
            pass
    cmd = [FFMPEG, '-v', 'error']
    if strict_xerror:
        cmd.append('-xerror')
    cmd += ['-i', str(path), '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-']
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or (strict_xerror and r.stderr.strip()):
        raise RuntimeError(f'FFmpeg decode failed (rc={r.returncode}): {r.stderr.decode("utf8", errors="replace").strip()[:220]}')
    arr = np.frombuffer(r.stdout, np.float32).astype(np.float64)
    if len(arr) % 2 == 1:
        arr = arr[:-1]
    return arr.reshape(-1, 2), SR


def analyze_audio(a: np.ndarray, sr: int = SR) -> Dict[str, Any]:
    """Measure duration, onset, RMS/peak, loopability, and compact perceptual fingerprint."""
    x = np.asarray(a, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    n = len(x)
    dur = n / float(sr) if sr > 0 else 0.0
    if n < 32 or not np.all(np.isfinite(x)):
        return {'valid': False, 'reason': 'empty_or_nonfinite', 'duration_s': round(dur, 4)}
    mono = x.mean(axis=1)
    pk = float(np.abs(x).max())
    if pk < 1e-4:
        return {'valid': False, 'reason': 'silent', 'duration_s': round(dur, 4)}
    rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms, 1e-12)))
    peak_db = float(20.0 * np.log10(max(pk, 1e-12)))
    if rms_db < -62.0:
        return {'valid': False, 'reason': f'too_quiet({rms_db:.1f}dB)', 'duration_s': round(dur, 4)}

    # Audible onset (-30 dB relative to peak)
    thr = pk * (10.0 ** (-30.0 / 20.0))
    idx = np.nonzero(np.abs(x).max(axis=1) >= thr)[0]
    onset_s = float(idx[0]) / sr if len(idx) else 0.0

    # Compact spectral-temporal fingerprint for near-duplicate detection:
    # 8 time slices × 8 log-frequency energy bands, quantized to integer buckets
    seg = mono[:min(n, sr * 4)]
    slices = np.array_split(seg, 8)
    fp_vec = []
    for sl in slices:
        if len(sl) < 16:
            fp_vec.extend([0] * 8)
            continue
        sp = np.abs(np.fft.rfft(sl)) + 1e-12
        freqs = np.fft.rfftfreq(len(sl), d=1.0 / sr)
        edges = [20, 120, 300, 700, 1500, 3000, 6000, 12000, 24000]
        tot = float(sp.sum())
        for b0, b1 in zip(edges[:-1], edges[1:]):
            m = (freqs >= b0) & (freqs < b1)
            val = float(sp[m].sum()) / tot if m.any() else 0.0
            fp_vec.append(int(round(val * 20.0)))
    # Include coarse duration bucket (50ms steps) so very different lengths don't collide
    fp_key = f'd{int(round(dur * 20))}:' + hashlib.sha256(bytes(fp_vec)).hexdigest()[:16]

    return {
        'valid': True,
        'duration_s': round(dur, 4),
        'onset_s': round(onset_s, 4),
        'rms_db': round(rms_db, 2),
        'peak_db': round(peak_db, 2),
        'channels': int(x.shape[1]),
        'sample_rate': int(sr),
        'audio_fp': fp_key,
    }


def validate_asset(path: str) -> Tuple[bool, Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return False, {'valid': False, 'reason': 'missing_file'}
    try:
        a, sr = decode_audio_48k(p)
    except Exception as exc:
        return False, {'valid': False, 'reason': f'decode_failed: {exc}'}
    info = analyze_audio(a, sr=sr)
    info['sha256'] = sha256_file(p)
    info['bytes'] = p.stat().st_size
    return bool(info.get('valid')), info


def import_pack(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Import and validate a single license-cleared external pack described by `manifest`.

    Required manifest keys:
      pack_id, source_url, revision, license, attribution, root_dir (or zip_path)
    """
    lic = str(manifest.get('license', '')).strip()
    if lic not in ALLOWED_LICENSES:
        raise PermissionError(f'License "{lic}" for pack "{manifest.get("pack_id")}" is not in allowlist {sorted(ALLOWED_LICENSES)}')

    pack_id = str(manifest['pack_id'])
    if manifest.get('zip_path') and not manifest.get('root_dir'):
        dest = RUNTIME_SFX_ROOT / pack_id
        safe_extract_zip(Path(manifest['zip_path']), dest)
        root = dest
    else:
        root = Path(manifest['root_dir']).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Pack directory not found: {root}')

    # Optional metadata index (e.g. wyzowl sounds.json)
    meta_by_name: Dict[str, Dict[str, Any]] = {}
    if manifest.get('metadata_json') and Path(manifest['metadata_json']).is_file():
        raw_meta = json.loads(Path(manifest['metadata_json']).read_text(encoding='utf8'))
        items = raw_meta if isinstance(raw_meta, list) else raw_meta.get('sounds', raw_meta.get('items', []))
        if isinstance(items, dict):
            items = [{'name': k, **(v if isinstance(v, dict) else {})} for k, v in items.items()]
        for it in items:
            if not isinstance(it, dict):
                continue
            fn = Path(str(it.get('file') or it.get('path') or it.get('filename') or it.get('id') or it.get('name') or '')).stem.lower()
            if fn:
                meta_by_name[fn] = it

    exts = {'.wav', '.ogg', '.flac', '.mp3'}
    audio_files = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in exts and not p.name.startswith('.'))

    entries = []
    rejected = []
    for idx, fpath in enumerate(audio_files):
        ok, info = validate_asset(str(fpath))
        if not ok:
            rejected.append({'file': str(fpath.relative_to(root)), 'reason': info.get('reason')})
            continue
        stem = fpath.stem
        rel = str(fpath.relative_to(root))
        parent_cat = fpath.parent.name if fpath.parent != root else ''
        md = meta_by_name.get(stem.lower(), {})
        raw_tags = md.get('tags', [])
        if isinstance(raw_tags, str):
            raw_tags = [t.strip() for t in re.split(r'[,;\s]+', raw_tags) if t.strip()]
        toks = [t for t in re.split(r'[^a-z0-9]+', (stem + ' ' + parent_cat).lower()) if len(t) >= 2]
        tags = sorted(set(toks + [str(t).lower() for t in raw_tags]))
        cat = classify_sfx(stem, tags=tags, source_cat=str(md.get('category') or parent_cat))
        sem = str(md.get('name') or stem).lower().replace('-', '_')
        dur = info['duration_s']
        loopable = bool(dur >= 2.5 and cat in ('weather_env', 'ambient_stingers', 'mystery_suspense'))
        entries.append({
            'id': f'{pack_id.upper()}-{idx+1:04d}',
            'name': stem,
            'pack_id': pack_id,
            'category': cat,
            'semantic_event': sem,
            'intensity': 'high' if info['rms_db'] > -14 else ('soft' if info['rms_db'] < -26 else 'medium'),
            'tags': tags,
            'duration_s': dur,
            'onset_s': info['onset_s'],
            'rms_db': info['rms_db'],
            'peak_db': info['peak_db'],
            'channels': info['channels'],
            'sample_rate': info['sample_rate'],
            'loopable': loopable,
            'source_kind': 'external_cc0_pack',
            'source_url': manifest.get('source_url', ''),
            'revision': manifest.get('revision', ''),
            'license': lic,
            'attribution': manifest.get('attribution', ''),
            'sha256': info['sha256'],
            'audio_fp': info['audio_fp'],
            'rel_path': f'{pack_id}/{rel}',
            'format': fpath.suffix.lower().lstrip('.'),
            'ready': True,
        })
    return {
        'pack_id': pack_id,
        'license': lic,
        'source_url': manifest.get('source_url', ''),
        'revision': manifest.get('revision', ''),
        'attribution': manifest.get('attribution', ''),
        'scanned_files': len(audio_files),
        'valid_entries': entries,
        'rejected_files': rejected,
    }


def generate_variant(seed: int, parameters: Dict[str, Any]) -> np.ndarray:
    fn = parameters.get('generator')
    params = dict(parameters.get('params', parameters))
    params.pop('generator', None)
    return proc_gen.generate_variant(fn, seed=seed, parameters=params)


def build_procedural_entries(render_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Build and decode-verify every procedural preset from kit/audio/procedural/generators.py."""
    specs = proc_gen.build_procedural_specs()
    entries = []
    for sp in specs:
        a = proc_gen.generate_variant(sp['generator'], seed=sp['params']['seed'], parameters=sp['params'])
        info = analyze_audio(a, sr=SR)
        if not info.get('valid'):
            continue
        pcm = (np.clip(a, -1.0, 1.0) * 32767.0).astype(np.int16)
        sha = hashlib.sha256(pcm.tobytes()).hexdigest()
        rel_path = None
        if render_dir is not None:
            out_wav = render_dir / f'{sp["id"]}.wav'
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            wavfile.write(str(out_wav), SR, pcm)
            rel_path = f'procedural/{sp["id"]}.wav'
        entries.append({
            'id': sp['id'],
            'name': sp['semantic_event'],
            'pack_id': 'procedural_builtin',
            'category': sp['category'],
            'semantic_event': sp['semantic_event'],
            'intensity': sp['intensity'],
            'tags': sorted(set(sp['tags'])),
            'duration_s': info['duration_s'],
            'onset_s': info['onset_s'],
            'rms_db': info['rms_db'],
            'peak_db': info['peak_db'],
            'channels': 2,
            'sample_rate': SR,
            'loopable': bool(sp.get('loopable', False)),
            'source_kind': 'procedural_builtin',
            'generator': sp['generator'],
            'params': sp['params'],
            'source_url': 'internal://kit/audio/procedural/generators.py',
            'revision': 'builtin-a7',
            'license': sp['license'],
            'attribution': sp['attribution'],
            'sha256': sha,
            'audio_fp': info['audio_fp'],
            'rel_path': rel_path,
            'format': 'procedural_48k',
            'ready': True,
        })
    return entries


def build_catalog(
    pack_manifests: List[Dict[str, Any]],
    include_procedural: bool = True,
    procedural_wav_dir: Optional[Path] = None,
    catalog_out: Optional[Path] = None,
    license_manifest_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Assemble deduplicated, license-verified SFX catalog across external CC0 packs + procedural bank."""
    raw_entries: List[Dict[str, Any]] = []
    pack_reports = []
    for m in pack_manifests:
        rep = import_pack(m)
        pack_reports.append({
            'pack_id': rep['pack_id'],
            'license': rep['license'],
            'source_url': rep['source_url'],
            'revision': rep['revision'],
            'attribution': rep['attribution'],
            'scanned_files': rep['scanned_files'],
            'valid_count': len(rep['valid_entries']),
            'rejected_count': len(rep['rejected_files']),
        })
        raw_entries.extend(rep['valid_entries'])

    if include_procedural:
        proc_entries = build_procedural_entries(render_dir=procedural_wav_dir)
        pack_reports.append({
            'pack_id': 'procedural_builtin',
            'license': 'MIT-original-procedural',
            'source_url': 'internal://kit/audio/procedural/generators.py',
            'revision': 'builtin-a7',
            'attribution': 'Original procedural DSP synthesis (roblox-animation)',
            'scanned_files': len(proc_entries),
            'valid_count': len(proc_entries),
            'rejected_count': 0,
        })
        raw_entries.extend(proc_entries)

    seen_sha = set()
    seen_fp = set()
    unique_entries = []
    exact_dups = 0
    near_dups = 0
    for e in raw_entries:
        if e['sha256'] in seen_sha:
            exact_dups += 1
            continue
        if e['audio_fp'] in seen_fp:
            near_dups += 1
            continue
        seen_sha.add(e['sha256'])
        seen_fp.add(e['audio_fp'])
        unique_entries.append(e)

    cat_counts = {c: 0 for c in CATEGORIES}
    for e in unique_entries:
        cat_counts[e['category']] = cat_counts.get(e['category'], 0) + 1

    catalog = {
        'schema_version': '1.0',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'target_count': 1000,
        'summary': {
            'total_scanned_valid': len(raw_entries),
            'unique_ready_assets': len(unique_entries),
            'external_cc0_ready': sum(1 for e in unique_entries if e['source_kind'] == 'external_cc0_pack'),
            'procedural_ready': sum(1 for e in unique_entries if e['source_kind'] == 'procedural_builtin'),
            'exact_duplicates_removed': exact_dups,
            'near_duplicates_removed': near_dups,
            'category_counts': cat_counts,
            'target_reached': len(unique_entries) >= 1000,
        },
        'packs': pack_reports,
        'assets': unique_entries,
    }
    if catalog_out:
        p = Path(catalog_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(catalog, indent=1), encoding='utf8')
    if license_manifest_out:
        lp = Path(license_manifest_out)
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(json.dumps({
            'schema_version': '1.0',
            'created_utc': catalog['created_utc'],
            'allowed_licenses': sorted(ALLOWED_LICENSES),
            'packs': pack_reports,
            'summary': catalog['summary'],
        }, indent=2), encoding='utf8')
    return catalog


def load_catalog(path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(path) if path else DEFAULT_CATALOG_PATH
    if p.is_file():
        return json.loads(p.read_text(encoding='utf8'))
    # Offline fallback to built-in procedural bank if external catalog not yet built
    return build_catalog([], include_procedural=True)


def runtime_root(override: Optional[Path] = None) -> Path:
    import sfx_meme_pack as _mp
    return _mp.runtime_root(override)


def runtime_sfx_root(override: Optional[Path] = None) -> Path:
    return runtime_root(override) / 'sfx_packs'


def resolve_asset_audio(
    asset: Dict[str, Any],
    packs_root: Optional[Path] = None,
    strict_release: bool = False,
) -> np.ndarray:
    """Load or synthesize a catalog asset as stereo float64 @ 48 kHz.

    Hardened release guarantees:
      - Enforces canonical root containment (rejects path traversal & symlink escape).
      - In `strict_release=True`, forbids `BLOX_SKIP_SFX_HASH=1` bypass, verifies rights allowlist,
        checks SHA-256, and decodes via `strict_xerror=True`.
      - Never resolves unpromoted/rights-unverified user meme clips.
    """
    import sfx_meme_pack as _mp
    if asset.get('source_kind') == 'procedural_builtin':
        a = proc_gen.generate_variant(asset['generator'], seed=asset['params']['seed'], parameters=asset['params'])
        if strict_release:
            an = analyze_audio(a, sr=SR)
            if not an.get('valid'):
                raise RuntimeError(f'Procedural SFX invalid ({an.get("reason")}): {asset.get("id")}')
        return a

    # Promoted user meme clip
    if asset.get('pack_id') == 'user_roblox_viral_memes' or str(asset.get('id', '')).startswith('USER-MEME-'):
        ok_r, st_r, reasons = _mp.verify_meme_rights(asset)
        if not ok_r or not asset.get('promoted_to_production'):
            raise PermissionError(f'Unverified/unpromoted user meme rejected ({st_r}): {"; ".join(reasons)}')
        root = Path(packs_root).resolve() if packs_root else runtime_sfx_root()
        if asset.get('rel_path_prod'):
            p_raw = root / str(asset['rel_path_prod'])
        elif asset.get('promoted_path') and Path(str(asset['promoted_path'])).is_file():
            p_raw = Path(str(asset['promoted_path']))
        else:
            p_raw = root / str(asset.get('rel_path') or '')
        p = _mp.ensure_within(p_raw, root)
        if not p.is_file():
            raise FileNotFoundError(f'Promoted meme asset missing: {p}')
        if asset.get('sha256'):
            actual = sha256_file(p)
            if actual != asset['sha256']:
                raise RuntimeError(f'Promoted meme hash mismatch for {asset["id"]}: expected {asset["sha256"][:12]}, got {actual[:12]}')
        a, _ = decode_audio_48k(p, strict_xerror=True)
        return a

    lic = str(asset.get('license') or '').strip()
    if strict_release and lic not in ALLOWED_LICENSES:
        raise PermissionError(f'SFX license {lic!r} not in allowlist for release: {asset.get("id")}')

    root = Path(packs_root).resolve() if packs_root else runtime_sfx_root()
    rel = str(asset.get('rel_path') or '').strip()
    if not rel or rel.startswith('/') or '..' in Path(rel).parts:
        raise PermissionError(f'Unsafe relative SFX path rejected: {rel!r}')
    p = _mp.ensure_within(root / rel, root)
    if not p.is_file():
        raise FileNotFoundError(f'External SFX asset missing locally: {p} (id={asset.get("id")})')
    # Verify hash integrity (never allow BLOX_SKIP_SFX_HASH bypass in strict_release)
    skip_hash = (not strict_release) and (os.environ.get('BLOX_SKIP_SFX_HASH') == '1')
    a = None
    if asset.get('sha256') and not skip_hash:
        actual = sha256_file(p)
        if actual != asset['sha256']:
            is_foleykit = (str(asset.get('pack_id') or '') == 'foleykit_cc0')
            if is_foleykit:
                a_cand, sr_cand = decode_audio_48k(p, strict_xerror=strict_release)
                an = analyze_audio(a_cand, sr=sr_cand)
                fk_sha = _git_head_if_repo(root / 'foleykit_repo')
                cat_meta = asset
                if not cat_meta.get('audio_fp') or not cat_meta.get('revision'):
                    for _ca in (load_catalog().get('assets') or []):
                        if _ca.get('id') == asset.get('id'):
                            cat_meta = _ca
                            break
                exp_rev = str(cat_meta.get('revision') or '')
                rev_ok = bool(fk_sha and exp_rev and fk_sha.startswith(exp_rev[:12]))
                fp_ok = bool(cat_meta.get('audio_fp') and an.get('audio_fp') == cat_meta.get('audio_fp'))
                dur_ok = abs(float(an.get('duration_s', -99.0)) - float(cat_meta.get('duration_s') or 0.0)) <= 0.002
                rms_ok = abs(float(an.get('rms_db', -99.0)) - float(cat_meta.get('rms_db') or 0.0)) <= 0.05
                pk_ok = abs(float(an.get('peak_db', -99.0)) - float(cat_meta.get('peak_db') or 0.0)) <= 0.05
                if an.get('valid') and rev_ok and fp_ok and dur_ok and rms_ok and pk_ok:
                    a = a_cand
                else:
                    raise RuntimeError(
                        f'SFX hash mismatch for {asset["id"]}: expected {asset["sha256"][:12]}, got {actual[:12]} '
                        f'(foleykit cross-arch check failed: rev={rev_ok}, fp={fp_ok}, dur={dur_ok}, rms={rms_ok}, pk={pk_ok})'
                    )
            else:
                raise RuntimeError(f'SFX hash mismatch for {asset["id"]}: expected {asset["sha256"][:12]}, got {actual[:12]}')
    if a is None:
        a, _ = decode_audio_48k(p, strict_xerror=strict_release)
    return a


def _license_group(lic: str, source_kind: str) -> str:
    l = str(lic or '').strip()
    if source_kind == 'procedural_builtin':
        return 'MIT_PROCEDURAL'
    if l in ('CC0', 'CC0-1.0', 'PUBLIC-DOMAIN'):
        return 'CC0'
    if 'MIT' in l:
        return 'MIT_SYNTH_EXTERNAL'
    return 'OTHER_OR_UNKNOWN'


def _git_head_if_repo(path: Path) -> Optional[str]:
    if not (path / '.git').exists():
        return None
    try:
        r = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return None


def audit_sfx_library(
    runtime_root_override: Optional[Path] = None,
    catalog_path: Optional[Path] = None,
    report_dir: Optional[Path] = None,
    strict_xerror: bool = True,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Audit EVERY entry in kit/audio/sfx/catalog.json (external files + procedural generators).

    Rehashes external files, runs strict `-xerror` decode, verifies containment & allowlisted
    licenses (distinguishing CC0 vs MIT-synthesized vs MIT-procedural honestly), verifies
    procedural output via actual DSP generation, and computes exact + near-duplicate statistics.
    """
    import csv as _csv
    from concurrent.futures import ThreadPoolExecutor
    import sfx_meme_pack as _mp

    rt = runtime_root(runtime_root_override)
    sfx_root = rt / 'sfx_packs'
    cat = load_catalog(catalog_path)
    assets = list(cat.get('assets') or [])

    foleykit_repo_sha = _git_head_if_repo(sfx_root / 'foleykit_repo')

    def _audit_one(a: Dict[str, Any]) -> Dict[str, Any]:
        aid = str(a.get('id', ''))
        sk = str(a.get('source_kind', ''))
        lic = str(a.get('license', ''))
        lgrp = _license_group(lic, sk)
        base_rec = {
            'id': aid,
            'name': str(a.get('name', '')),
            'pack_id': str(a.get('pack_id', '')),
            'category': str(a.get('category', '')),
            'semantic_event': str(a.get('semantic_event', '')),
            'tags': list(a.get('tags') or []),
            'source_kind': sk,
            'license': lic,
            'license_group': lgrp,
            'rel_path': a.get('rel_path'),
            'expected_sha256': a.get('sha256', ''),
            'local_path': None,
            'sha256': '',
            'hash_match_mode': '',
            'duration_s': a.get('duration_s'),
            'onset_s': a.get('onset_s'),
            'rms_db': a.get('rms_db'),
            'peak_db': a.get('peak_db'),
            'audio_fp': a.get('audio_fp', ''),
            'status': 'UNKNOWN',
            'reason': '',
            'renderable': False,
        }
        if lic not in ALLOWED_LICENSES:
            base_rec['status'] = 'RIGHTS_BLOCKED'
            base_rec['reason'] = f'License {lic!r} not in allowlist'
            return base_rec

        if sk == 'procedural_builtin':
            try:
                wav_arr = proc_gen.generate_variant(a['generator'], seed=a['params']['seed'], parameters=a['params'])
                an = analyze_audio(wav_arr, sr=SR)
                if not an.get('valid'):
                    base_rec['status'] = 'CORRUPT'
                    base_rec['reason'] = f'Procedural invalid: {an.get("reason")}'
                    return base_rec
                pcm = (np.clip(wav_arr, -1.0, 1.0) * 32767.0).astype(np.int16)
                sha = hashlib.sha256(pcm.tobytes()).hexdigest()
                base_rec.update({
                    'sha256': sha,
                    'hash_match_mode': 'PROCEDURAL_SYNTH',
                    'duration_s': an['duration_s'],
                    'onset_s': an['onset_s'],
                    'rms_db': an['rms_db'],
                    'peak_db': an['peak_db'],
                    'audio_fp': an['audio_fp'],
                    'status': 'READY_PROCEDURAL_VERIFIED',
                    'renderable': True,
                })
                return base_rec
            except Exception as exc:
                base_rec['status'] = 'CORRUPT'
                base_rec['reason'] = f'Procedural error: {exc}'
                return base_rec

        # External file check
        rel = str(a.get('rel_path') or '').strip()
        try:
            lp = _mp.ensure_within(sfx_root / rel, sfx_root)
        except Exception as exc:
            base_rec['status'] = 'RIGHTS_BLOCKED'
            base_rec['reason'] = str(exc)
            return base_rec
        if not lp.is_file():
            base_rec['status'] = 'MISSING'
            base_rec['reason'] = f'File not found under {sfx_root}'
            return base_rec

        base_rec['local_path'] = str(lp)
        base_rec['local_rel_path'] = runtime_paths.to_portable_relpath(lp, rt)
        actual_sha = sha256_file(lp)
        base_rec['sha256'] = actual_sha
        expected_sha = str(a.get('sha256') or '')
        sha_exact = (not expected_sha) or (actual_sha == expected_sha)
        is_cross_arch_synth_pack = (str(a.get('pack_id') or '') == 'foleykit_cc0')
        if not sha_exact and not is_cross_arch_synth_pack:
            base_rec['status'] = 'CORRUPT'
            base_rec['hash_match_mode'] = 'MISMATCH'
            base_rec['reason'] = f'SHA256 mismatch: expected {expected_sha[:12]}, got {actual_sha[:12]}'
            return base_rec

        try:
            arr, sr = decode_audio_48k(lp, strict_xerror=strict_xerror)
            an = analyze_audio(arr, sr=sr)
            if not an.get('valid'):
                base_rec['status'] = 'CORRUPT'
                base_rec['hash_match_mode'] = 'INVALID_AUDIO'
                base_rec['reason'] = f'Audio invalid: {an.get("reason")}'
                return base_rec
            if sha_exact:
                hmode = 'EXACT_SHA256'
            else:
                # Locally synthesized procedural external pack (foleykit_cc0): allow documented cross-arch
                # IEEE-754 float rounding ONLY when pinned git revision, exact spectral fingerprint,
                # duration (<=2ms), RMS (<=0.05dB), and peak (<=0.05dB) ALL match.
                exp_rev = str(a.get('revision') or '')
                rev_ok = bool(foleykit_repo_sha and exp_rev and foleykit_repo_sha.startswith(exp_rev[:12]))
                fp_ok = bool(a.get('audio_fp') and an['audio_fp'] == a.get('audio_fp'))
                dur_ok = abs(float(an['duration_s']) - float(a.get('duration_s') or 0.0)) <= 0.002
                rms_ok = abs(float(an['rms_db']) - float(a.get('rms_db') or 0.0)) <= 0.05
                pk_ok = abs(float(an['peak_db']) - float(a.get('peak_db') or 0.0)) <= 0.05
                if not (rev_ok and fp_ok and dur_ok and rms_ok and pk_ok):
                    base_rec['status'] = 'CORRUPT'
                    base_rec['hash_match_mode'] = 'MISMATCH'
                    base_rec['reason'] = (
                        f'SHA256 mismatch: expected {expected_sha[:12]}, got {actual_sha[:12]} '
                        f'(cross-arch check failed: rev={rev_ok}, fp={fp_ok}, dur={dur_ok}, rms={rms_ok}, pk={pk_ok})'
                    )
                    return base_rec
                hmode = 'CROSS_ARCH_FLOAT_TOLERANCE'
                base_rec['reason'] = (
                    f'Cross-arch procedural float tolerance verified (pinned git {exp_rev[:12]}, '
                    f'exact audio_fp={an["audio_fp"]}, raw sha {actual_sha[:12]} vs baseline {expected_sha[:12]})'
                )
            base_rec.update({
                'hash_match_mode': hmode,
                'duration_s': an['duration_s'],
                'onset_s': an['onset_s'],
                'rms_db': an['rms_db'],
                'peak_db': an['peak_db'],
                'audio_fp': an['audio_fp'],
                'status': 'READY_LOCAL_VERIFIED',
                'renderable': True,
            })
            return base_rec
        except Exception as exc:
            base_rec['status'] = 'CORRUPT'
            base_rec['hash_match_mode'] = 'DECODE_ERROR'
            base_rec['reason'] = str(exc)[:220]
            return base_rec

    workers = max(1, min(int(max_workers), 4))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        records = list(ex.map(_audit_one, assets))

    # Deduplication accounting across actually verified renderable assets
    seen_sha: Dict[str, str] = {}
    seen_fp: Dict[str, str] = {}
    dedup_rows = []
    exact_dups = 0
    near_dups = 0
    unique_renderable = 0
    status_counts: Dict[str, int] = {}
    lic_group_counts: Dict[str, int] = {}
    cat_unique_counts: Dict[str, int] = {c: 0 for c in CATEGORIES}
    rejected_rows = []

    for r in records:
        st = r['status']
        status_counts[st] = status_counts.get(st, 0) + 1
        if not r['renderable']:
            rejected_rows.append(r)
            continue
        is_dup = False
        if r['sha256'] in seen_sha:
            exact_dups += 1
            is_dup = True
            dedup_rows.append({'id': r['id'], 'duplicate_of': seen_sha[r['sha256']], 'kind': 'exact_sha256', 'sha256': r['sha256'][:16], 'audio_fp': r['audio_fp']})
        elif r['audio_fp'] in seen_fp:
            near_dups += 1
            is_dup = True
            dedup_rows.append({'id': r['id'], 'duplicate_of': seen_fp[r['audio_fp']], 'kind': 'near_spectral_fp', 'sha256': r['sha256'][:16], 'audio_fp': r['audio_fp']})
        else:
            seen_sha[r['sha256']] = r['id']
            seen_fp[r['audio_fp']] = r['id']
            unique_renderable += 1
            lic_group_counts[r['license_group']] = lic_group_counts.get(r['license_group'], 0) + 1
            cat_unique_counts[r['category']] = cat_unique_counts.get(r['category'], 0) + 1
        r['is_duplicate'] = is_dup

    # Inspect actual pinned upstream git revisions & license files in local pack checkouts
    upstream_audit = {}
    for pname, rel_d in [
        ('wyzowl_sfx_kit', 'wyzowl_sfx_kit'),
        ('foleykit_repo', 'foleykit_repo'),
        ('pepperonas_sfx', 'pepperonas_sfx'),
    ]:
        pdir = sfx_root / rel_d
        if pdir.is_dir():
            lic_files = sorted(f.name for f in pdir.iterdir() if f.is_file() and 'licen' in f.name.lower())
            upstream_audit[pname] = {
                'present': True,
                'git_sha': _git_head_if_repo(pdir),
                'license_files': lic_files,
            }
        else:
            upstream_audit[pname] = {'present': False, 'git_sha': None, 'license_files': []}

    summary = {
        'schema_version': '1.0',
        'audited_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'runtime_sfx_root': str(sfx_root),
        'strict_xerror': bool(strict_xerror),
        'baseline_catalog_entries': len(assets),
        'renderable_total': sum(1 for r in records if r['renderable']),
        'unique_renderable_rights_cleared': unique_renderable,
        'target_1000_met': unique_renderable >= 1000,
        'exact_duplicates_detected': exact_dups,
        'near_duplicates_detected': near_dups,
        'near_dup_rule': '8x8 log-freq spectral energy quantized (0..20) + 50ms duration bucket; subjective false-merge risk possible for very short clicks',
        'status_counts': status_counts,
        'license_group_unique_counts': lic_group_counts,
        'category_unique_counts': cat_unique_counts,
        'missing_count': status_counts.get('MISSING', 0),
        'corrupt_count': status_counts.get('CORRUPT', 0),
        'rights_blocked_count': status_counts.get('RIGHTS_BLOCKED', 0),
        'exact_sha256_count': sum(1 for r in records if r.get('hash_match_mode') == 'EXACT_SHA256'),
        'cross_arch_float_tolerance_count': sum(1 for r in records if r.get('hash_match_mode') == 'CROSS_ARCH_FLOAT_TOLERANCE'),
        'upstream_pack_audit': upstream_audit,
    }
    doc = {'summary': summary, 'records': records}
    _mp._write_atomic_json(rt / 'audio_index' / 'sfx_local_inventory.json', doc)

    if report_dir is not None:
        rdir = Path(report_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        _mp._write_atomic_json(rdir / 'SFX_INVENTORY.json', doc)
        with (rdir / 'SFX_REJECTED.csv').open('w', encoding='utf8', newline='') as fh:
            w = _csv.DictWriter(fh, fieldnames=['id', 'pack_id', 'category', 'license', 'status', 'rel_path', 'reason'])
            w.writeheader()
            for r in rejected_rows:
                w.writerow({k: r.get(k, '') for k in ['id', 'pack_id', 'category', 'license', 'status', 'rel_path', 'reason']})
        with (rdir / 'SFX_DEDUP_REPORT.csv').open('w', encoding='utf8', newline='') as fh:
            w = _csv.DictWriter(fh, fieldnames=['id', 'duplicate_of', 'kind', 'sha256', 'audio_fp'])
            w.writeheader()
            w.writerows(dedup_rows)
    return doc


def load_local_sfx_inventory(runtime_root_override: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    rt = runtime_root(runtime_root_override)
    p = rt / 'audio_index' / 'sfx_local_inventory.json'
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding='utf8'))
        sfx_root = rt / 'sfx_packs'
        for r in doc.get('records') or []:
            if r.get('source_kind') == 'external_cc0_pack' and r.get('rel_path'):
                try:
                    lp = runtime_paths.ensure_within(sfx_root / str(r['rel_path']), sfx_root)
                    r['local_path'] = str(lp)
                except Exception:
                    pass
        return doc
    except Exception:
        return None


def sync_official_sfx_packs(
    runtime_root_override: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    allow_network: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Acquire pinned official CC0/MIT SFX source packs from `sfx_packs_manifest.json` into shared runtime.

    Clones/checks out exact pinned Git commits outside public Git (`<runtime_root>/sfx_packs/`),
    preserving upstream LICENSE files and exact catalog `rel_path` layout. Never overwrites valid local checkouts.
    """
    rt = runtime_root(runtime_root_override)
    sfx_root = rt / 'sfx_packs'
    sfx_root.mkdir(parents=True, exist_ok=True)
    mpath = Path(manifest_path) if manifest_path else DEFAULT_PACKS_MANIFEST_PATH
    mf = json.loads(mpath.read_text(encoding='utf8'))
    results: List[Dict[str, Any]] = []

    cat_expected_by_pack: Dict[str, List[str]] = {}
    if DEFAULT_CATALOG_PATH.is_file():
        try:
            _cat_doc = json.loads(DEFAULT_CATALOG_PATH.read_text(encoding='utf8'))
            for _a in _cat_doc.get('assets') or []:
                if _a.get('source_kind') == 'external_cc0_pack' and _a.get('rel_path'):
                    cat_expected_by_pack.setdefault(str(_a.get('pack_id') or ''), []).append(str(_a['rel_path']))
        except Exception:
            pass

    for pack in mf.get('packs') or []:
        pid = str(pack.get('pack_id') or '')
        src_url = str(pack.get('source_url') or '')
        rev = str(pack.get('revision') or '')
        lic = str(pack.get('license') or '')
        if not src_url.startswith('https://github.com/'):
            results.append({'pack_id': pid, 'status': 'BUILTIN_SKIPPED', 'license': lic})
            continue
        if lic not in ALLOWED_LICENSES:
            results.append({'pack_id': pid, 'status': 'RIGHTS_BLOCKED', 'license': lic})
            continue

        target_dir = runtime_paths.ensure_within(sfx_root / pid, sfx_root)
        # Check if expected files from catalog are already present
        expected_rels = cat_expected_by_pack.get(pid) or []
        expected_min = len(expected_rels) if expected_rels else int(pack.get('valid_count') or 1)
        if expected_rels:
            present_expected = sum(1 for rel in expected_rels if (sfx_root / rel).is_file())
            already_warm = (present_expected >= expected_min)
        else:
            existing_wavs = list(target_dir.rglob('*.wav')) if target_dir.is_dir() else []
            present_expected = len(existing_wavs)
            already_warm = (present_expected >= expected_min)
        if already_warm:
            results.append({
                'pack_id': pid, 'status': 'WARM_CACHE_REUSED', 'path': str(target_dir),
                'wav_count': present_expected, 'revision': rev, 'license': lic,
            })
            continue
        if not allow_network:
            results.append({
                'pack_id': pid, 'status': 'OFFLINE_MISSING', 'path': str(target_dir),
                'wav_count': present_expected, 'expected': expected_min,
            })
            continue
        if dry_run:
            results.append({
                'pack_id': pid, 'status': 'DRY_RUN_WOULD_SYNC', 'source_url': src_url,
                'revision': rev, 'target': str(target_dir),
            })
            continue

        lock_p = rt / 'locks' / f'sfx_pack_{pid}.lock'
        with runtime_paths.file_lock(lock_p):
            repo_dir = runtime_paths.ensure_within(
                sfx_root / ('foleykit_repo' if pid == 'foleykit_cc0' else pid), sfx_root
            )
            if not (repo_dir / '.git').exists():
                if repo_dir.exists():
                    shutil.rmtree(repo_dir)
                subprocess.run(['git', 'clone', '--no-checkout', src_url, str(repo_dir)], check=True, capture_output=True, text=True, timeout=300)
            subprocess.run(['git', '-C', str(repo_dir), 'fetch', '--depth', '1', 'origin', rev], check=False, capture_output=True, text=True, timeout=180)
            r_co = subprocess.run(['git', '-C', str(repo_dir), 'checkout', '--force', rev], capture_output=True, text=True, timeout=180)
            if r_co.returncode != 0:
                subprocess.run(['git', '-C', str(repo_dir), 'fetch', 'origin'], check=True, capture_output=True, text=True, timeout=300)
                subprocess.run(['git', '-C', str(repo_dir), 'checkout', '--force', rev], check=True, capture_output=True, text=True, timeout=180)

            # Pack-specific materialization matching kit/audio/sfx/catalog.json rel_paths
            if pid == 'foleykit_cc0':
                # Match upstream scripts/build_release.py exactly: render(name, loop=entry.loopable)
                # saved to <target_dir>/<entry.pack>/<entry.name>.wav (no _0 suffix).
                if target_dir.exists():
                    shutil.rmtree(target_dir)
                target_dir.mkdir(parents=True, exist_ok=True)
                src_pkg = repo_dir / 'src'
                if src_pkg.is_dir():
                    env_fk = os.environ.copy()
                    env_fk['PYTHONPATH'] = str(src_pkg) + (os.pathsep + env_fk['PYTHONPATH'] if env_fk.get('PYTHONPATH') else '')
                    render_code = (
                        "import sys\n"
                        "from pathlib import Path\n"
                        "from foleykit import CATALOGUE, names, render, save\n"
                        "out = Path(sys.argv[1])\n"
                        "for n in names():\n"
                        "    e = CATALOGUE[n]\n"
                        "    save(render(n), out / e.pack / f'{e.name}.wav')\n"
                    )
                    r_fk = subprocess.run(
                        [sys.executable, '-c', render_code, str(target_dir)],
                        cwd=str(repo_dir), env=env_fk, check=False, capture_output=True, text=True, timeout=600,
                    )
                    if r_fk.returncode != 0:
                        raise RuntimeError(f'foleykit render failed: {r_fk.stderr[-400:]}')
                for lf in repo_dir.iterdir():
                    if lf.is_file() and 'licen' in lf.name.lower():
                        shutil.copy2(lf, target_dir / lf.name)
            elif pid == 'pepperonas_sfx':
                # pepperonas/sound-effects may have prebuilt output/ or require pure-python synthesis script
                out_d = repo_dir / 'output'
                if not out_d.is_dir() or len(list(out_d.rglob('*.wav'))) < expected_min:
                    # Check if repo contains generator script
                    for gen_name in ('generate_all.py', 'generate.py', 'main.py'):
                        gp = repo_dir / gen_name
                        if gp.is_file():
                            subprocess.run([sys.executable, str(gp)], cwd=str(repo_dir), check=False, capture_output=True, text=True, timeout=300)
                            break

            if expected_rels:
                wavs_now = sum(1 for rel in expected_rels if (sfx_root / rel).is_file())
            else:
                wavs_now = len(list(target_dir.rglob('*.wav'))) if target_dir.is_dir() else 0
            results.append({
                'pack_id': pid,
                'status': 'SYNCED' if wavs_now >= expected_min else 'PARTIAL_NEEDS_BUILD',
                'path': str(target_dir),
                'repo_path': str(repo_dir),
                'git_head': _git_head_if_repo(repo_dir),
                'wav_count': wavs_now,
                'expected': expected_min,
                'license': lic,
            })

    return {'runtime_sfx_root': str(sfx_root), 'packs': results}


def find_sfx(
    event: str,
    tags: Optional[List[str]] = None,
    emotion: Optional[str] = None,
    duration: Optional[float] = None,
    category: Optional[str] = None,
    seed: int = 0,
    catalog: Optional[Dict[str, Any]] = None,
    prefer_procedural: bool = False,
    packs_root: Optional[Path] = None,
    excluded_ids: Optional[List[str]] = None,
    preferred_pack_ids: Optional[List[str]] = None,
    include_promoted_memes: bool = False,
    runtime_root_override: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Deterministically select the best locally available, rights-cleared SFX asset.

    Never returns missing, corrupt, quarantined, or unpromoted user meme clips.
    """
    import sfx_meme_pack as _mp
    cat_obj = catalog if catalog is not None else load_catalog()
    assets = list(cat_obj.get('assets', []))
    q_toks = set(re.findall(r'[a-z0-9]+', f'{event} {" ".join(tags or [])} {emotion or ""}'.lower()))
    root = Path(packs_root).resolve() if packs_root else runtime_sfx_root(runtime_root_override)
    excl = set(excluded_ids or [])
    pref_packs = set(preferred_pack_ids or [])

    # Check local inventory statuses if present (excludes quarantined/corrupt entries)
    inv_status: Dict[str, str] = {}
    if catalog is None:
        loc_inv = load_local_sfx_inventory(runtime_root_override)
        if loc_inv:
            inv_status = {r['id']: r.get('status', '') for r in loc_inv.get('records', [])}

    # Optionally include ONLY rights-cleared & promoted user meme assets
    if include_promoted_memes:
        m_inv = _mp.load_user_meme_inventory(runtime_root_override)
        for m in (m_inv or {}).get('records', []):
            if m.get('promoted_to_production') and m.get('status') == 'READY_LOCAL_VERIFIED':
                ok_m, _, _ = _mp.verify_meme_rights(m)
                if ok_m:
                    assets.append({
                        **m,
                        'name': m.get('display_name', m.get('filename', '')),
                        'category': 'comedy_reaction',
                        'semantic_event': str(m.get('suggested_usage', '')).lower(),
                        'tags': list(m.get('semantic_tags') or []),
                        'duration_s': float(m.get('actual_duration_s') or 1.0),
                        'source_kind': 'promoted_user_meme',
                        'ready': True,
                    })

    scored = []
    for a in assets:
        aid = a.get('id', '')
        if aid in excl or not a.get('ready', True):
            continue
        if aid in inv_status and not inv_status[aid].startswith('READY'):
            continue
        if category and a.get('category') != category:
            continue
        sk = a.get('source_kind', '')
        if sk == 'external_cc0_pack':
            rel = str(a.get('rel_path') or '')
            try:
                lp = _mp.ensure_within(root / rel, root)
            except Exception:
                continue
            if not lp.is_file():
                continue
        elif sk == 'promoted_user_meme':
            pp = Path(a.get('promoted_path') or '')
            if not pp.is_file():
                continue
        score = 0.0
        sem = str(a.get('semantic_event', '')).lower()
        ev_l = str(event or '').lower()
        if sem == ev_l:
            score += 20.0
        elif ev_l and ev_l in sem:
            score += 12.0
        atags = set(str(t).lower() for t in (a.get('tags') or []))
        overlap = len(q_toks & atags)
        score += overlap * 4.5
        if category and a.get('category') == category:
            score += 3.0
        if duration is not None:
            diff = abs(float(a.get('duration_s', 0.5)) - float(duration))
            score += max(0.0, 3.0 - diff * 2.0)
        if prefer_procedural and sk == 'procedural_builtin':
            score += 2.0
        if pref_packs and a.get('pack_id') in pref_packs:
            score += 3.5
        if score > 0:
            tie = int(hashlib.sha256(f'{seed}:{aid}'.encode('utf8')).hexdigest()[:8], 16)
            scored.append((-score, tie, a))
    if not scored:
        return None
    scored.sort(key=lambda x: (x[0], x[1]))
    return scored[0][2]


# Re-export Section 5A User Meme Pack API on sfx_registry for single-import ergonomics
def import_user_meme_pack(zip_path: str, runtime_root_override: Optional[Path] = None,
                          report_dir: Optional[Path] = None, pack_name: str = 'roblox_viral_meme_sounds',
                          base_catalog_path: Optional[Path] = None) -> Dict[str, Any]:
    import sfx_meme_pack as _mp
    return _mp.import_user_meme_pack(zip_path, runtime_root_override=runtime_root_override,
                                     report_dir=report_dir, pack_name=pack_name,
                                     base_catalog_path=base_catalog_path)


def audit_user_meme_pack(pack_id: Optional[str] = None, runtime_root_override: Optional[Path] = None,
                         report_dir: Optional[Path] = None) -> Dict[str, Any]:
    import sfx_meme_pack as _mp
    return _mp.audit_user_meme_pack(pack_id=pack_id, runtime_root_override=runtime_root_override, report_dir=report_dir)


def verify_meme_rights(asset: Dict[str, Any], usage_context: str = 'monetized_ugc') -> Tuple[bool, str, List[str]]:
    import sfx_meme_pack as _mp
    return _mp.verify_meme_rights(asset, usage_context=usage_context)


def promote_meme_asset(asset_id: str, rights_evidence: Dict[str, Any],
                       runtime_root_override: Optional[Path] = None) -> Dict[str, Any]:
    import sfx_meme_pack as _mp
    return _mp.promote_meme_asset(asset_id, rights_evidence, runtime_root_override=runtime_root_override)


def select_meme_sfx(event: str, mood: str = '', dialogue_regions: Optional[List[Tuple[float, float]]] = None,
                    inventory: Optional[Dict[str, Any]] = None, policy: Optional[Dict[str, Any]] = None,
                    seed: int = 0, onset_s: float = 0.0, exclude_music_like: bool = False) -> Dict[str, Any]:
    import sfx_meme_pack as _mp
    return _mp.select_meme_sfx(event, mood=mood, dialogue_regions=dialogue_regions, inventory=inventory,
                               policy=policy, seed=seed, onset_s=onset_s, exclude_music_like=exclude_music_like)


def main(argv: Optional[List[str]] = None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    subcommands = {'import-user-pack', 'audit-user-pack', 'preview-user-pack', 'promote-user-meme', 'audit', 'sync'}
    if raw_argv and raw_argv[0] in subcommands:
        sub = raw_argv[0]
        ap = argparse.ArgumentParser(prog=f'sfx_registry.py {sub}')
        ap.add_argument('--runtime-root', default=None)
        ap.add_argument('--report-dir', default=None)
        if sub == 'import-user-pack':
            ap.add_argument('--zip', required=True, dest='zip_path')
            ap.add_argument('--pack-name', default='roblox_viral_meme_sounds')
        elif sub == 'audit':
            ap.add_argument('--catalog', default=str(DEFAULT_CATALOG_PATH))
            ap.add_argument('--max-workers', type=int, default=4)
            ap.add_argument('--preview', action='store_true')
        elif sub == 'sync':
            ap.add_argument('--offline', action='store_true')
            ap.add_argument('--dry-run', action='store_true')
        elif sub == 'promote-user-meme':
            ap.add_argument('--asset-id', required=True)
            ap.add_argument('--license', required=True)
            ap.add_argument('--evidence-source', required=True)
        args = ap.parse_args(raw_argv[1:])
        rt = Path(args.runtime_root) if args.runtime_root else None
        rdir = Path(args.report_dir) if args.report_dir else None
        if sub == 'import-user-pack':
            doc = import_user_meme_pack(args.zip_path, runtime_root_override=rt, report_dir=rdir, pack_name=args.pack_name)
            print(json.dumps(doc['summary'], indent=2))
        elif sub == 'audit-user-pack':
            doc = audit_user_meme_pack(runtime_root_override=rt, report_dir=rdir)
            print(json.dumps(doc.get('summary', {}), indent=2))
        elif sub == 'preview-user-pack':
            import sfx_meme_pack as _mp
            inv = _mp.load_user_meme_inventory(rt)
            if not inv:
                sys.exit('No user meme inventory found; run import-user-pack first')
            out = _mp.export_meme_pack_reports(inv, rdir or (runtime_root(rt) / 'reports' / 'meme_preview'))
            print(json.dumps(out, indent=2))
        elif sub == 'promote-user-meme':
            rec = promote_meme_asset(args.asset_id, {'license': args.license, 'evidence_source': args.evidence_source}, runtime_root_override=rt)
            print(json.dumps({'id': rec['id'], 'status': rec['status'], 'promoted_path': rec['promoted_path']}, indent=2))
        elif sub == 'sync':
            res = sync_official_sfx_packs(runtime_root_override=rt, allow_network=not args.offline, dry_run=args.dry_run)
            print(json.dumps(res, indent=2))
        elif sub == 'audit':
            doc = audit_sfx_library(runtime_root_override=rt, catalog_path=Path(args.catalog), report_dir=rdir, max_workers=args.max_workers)
            if args.preview:
                import audio_preview, sfx_meme_pack as _mp
                pdir = rdir or (runtime_root(rt) / 'reports' / 'sfx_preview')
                audio_preview.generate_sfx_preview_html(doc, pdir / 'SFX_PREVIEW.html', meme_inventory=_mp.load_user_meme_inventory(rt))
            print(json.dumps(doc['summary'], indent=2))
        return

    ap = argparse.ArgumentParser(description='SFX Registry CLI (Stage A7 + R2.A4.R1)')
    ap.add_argument('--catalog', default=str(DEFAULT_CATALOG_PATH))
    ap.add_argument('--stats', action='store_true')
    ap.add_argument('--search', default=None)
    ap.add_argument('--category', default=None)
    ap.add_argument('--limit', type=int, default=20)
    args = ap.parse_args(raw_argv)

    cat = load_catalog(Path(args.catalog))
    if args.stats:
        print(json.dumps(cat['summary'], indent=2))
        return
    if args.search or args.category:
        hits = []
        q = (args.search or '').lower()
        for a in cat.get('assets', []):
            if args.category and a.get('category') != args.category:
                continue
            if q and q not in (a.get('name', '') + ' ' + a.get('semantic_event', '') + ' ' + ' '.join(a.get('tags', []))).lower():
                continue
            hits.append(a)
        for a in hits[:args.limit]:
            print(f'{a["id"]:18s} {a["category"]:18s} {a["duration_s"]:5.2f}s {a["license"]:22s} {a["semantic_event"]}')
        print(f'Matched {len(hits)} assets (showing up to {args.limit})')


if __name__ == '__main__':
    main()
