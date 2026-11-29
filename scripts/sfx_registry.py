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

SR = 48000
FFMPEG = os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg'
DEFAULT_CATALOG_PATH = REPO_ROOT / 'kit' / 'audio' / 'sfx' / 'catalog.json'
RUNTIME_SFX_ROOT = Path(os.environ.get('BLOX_RUNTIME_ROOT', str(Path.home() / '.local' / 'share' / 'roblox-animation-runtime'))) / 'sfx_packs'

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


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> List[Path]:
    """Extract zip safely, rejecting path traversal, absolute paths, and symlink members."""
    dest = dest_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    extracted = []
    with zipfile.ZipFile(zip_path, 'r') as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith('/') or '..' in Path(name).parts:
                raise ValueError(f'Unsafe zip path rejected: {name}')
            # Reject Unix symlinks (mode 0120000)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f'Symlink entry in zip rejected: {name}')
            target = (dest / name).resolve()
            if not str(target).startswith(str(dest) + os.sep) and target != dest:
                raise ValueError(f'Zip path escape rejected: {name}')
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, 'r') as src, target.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(target)
    return extracted


def decode_audio_48k(path: Path) -> Tuple[np.ndarray, int]:
    """Decode WAV/OGG/FLAC/MP3 to stereo float64 @ 48 kHz using scipy (fast WAV) or ffmpeg fallback."""
    if path.suffix.lower() == '.wav':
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
    # Resample / decode via ffmpeg to 48kHz stereo f32le
    r = subprocess.run(
        [FFMPEG, '-v', 'error', '-i', str(path), '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'],
        capture_output=True,
        check=True,
    )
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


def resolve_asset_audio(asset: Dict[str, Any], packs_root: Optional[Path] = None) -> np.ndarray:
    """Load or synthesize a catalog asset as stereo float64 @ 48 kHz."""
    if asset.get('source_kind') == 'procedural_builtin':
        return proc_gen.generate_variant(asset['generator'], seed=asset['params']['seed'], parameters=asset['params'])
    root = Path(packs_root) if packs_root else RUNTIME_SFX_ROOT
    rel = asset.get('rel_path', '')
    p = root / rel
    if not p.is_file():
        raise FileNotFoundError(f'External SFX asset missing locally: {p} (id={asset.get("id")})')
    # Verify hash integrity if present
    if asset.get('sha256') and os.environ.get('BLOX_SKIP_SFX_HASH') != '1':
        actual = sha256_file(p)
        if actual != asset['sha256']:
            raise RuntimeError(f'SFX hash mismatch for {asset["id"]}: expected {asset["sha256"][:12]}, got {actual[:12]}')
    a, _ = decode_audio_48k(p)
    return a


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
) -> Optional[Dict[str, Any]]:
    """Deterministically select the best ready SFX asset matching event/tags/category/duration."""
    cat_obj = catalog if catalog is not None else load_catalog()
    assets = cat_obj.get('assets', [])
    q_toks = set(re.findall(r'[a-z0-9]+', f'{event} {" ".join(tags or [])} {emotion or ""}'.lower()))
    root = Path(packs_root) if packs_root else RUNTIME_SFX_ROOT

    scored = []
    for a in assets:
        if not a.get('ready', True):
            continue
        if category and a.get('category') != category:
            continue
        # Ensure external asset actually exists on disk if offline
        if a.get('source_kind') == 'external_cc0_pack' and not (root / a.get('rel_path', '')).is_file():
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
        if prefer_procedural and a.get('source_kind') == 'procedural_builtin':
            score += 2.0
        if score > 0:
            # Deterministic tie-breaker using seed + id
            tie = int(hashlib.sha256(f'{seed}:{a["id"]}'.encode('utf8')).hexdigest()[:8], 16)
            scored.append((-score, tie, a))
    if not scored:
        return None
    scored.sort(key=lambda x: (x[0], x[1]))
    return scored[0][2]


def main():
    ap = argparse.ArgumentParser(description='SFX Registry CLI (Stage A7)')
    ap.add_argument('--catalog', default=str(DEFAULT_CATALOG_PATH))
    ap.add_argument('--stats', action='store_true')
    ap.add_argument('--search', default=None)
    ap.add_argument('--category', default=None)
    ap.add_argument('--limit', type=int, default=20)
    args = ap.parse_args()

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
