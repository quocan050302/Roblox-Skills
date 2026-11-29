#!/usr/bin/env python3
"""Voice Registry, Profile Resolution, Tensor Blending & Artifact Validation (Stage A6).

Provides:
  - load_catalog()
  - list_profiles(locale=None, group=None, role=None, ready_only=False)
  - healthcheck(check_cache=True)
  - resolve_voice(role_or_id, language='en-US', emotion=None, preferences=None)
  - load_voice_tensor(profile_or_id, pipeline)
  - validate_voice_artifact(wav_path, words_path=None)
  - normalize_word_timing(words, shot_idx=0, speaker='', voice_id='', provenance='native_kokoro')
  - estimate_acoustic_metrics(audio, sr=24000)
"""
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO_ROOT / 'kit' / 'audio' / 'voices' / 'catalog.json'
SR = 24000


def load_catalog(path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(path) if path else CATALOG_PATH
    return json.loads(p.read_text(encoding='utf8'))


def _find_kokoro_voice_cache_dirs() -> List[Path]:
    """Locate local HuggingFace Kokoro-82M snapshot voice directories without triggering network."""
    candidates = []
    hf_home = os.environ.get('HF_HOME')
    hf_hub = os.environ.get('HUGGINGFACE_HUB_CACHE')
    roots = []
    if hf_hub:
        roots.append(Path(hf_hub))
    if hf_home:
        roots.append(Path(hf_home) / 'hub')
    roots.append(Path.home() / '.cache' / 'huggingface' / 'hub')
    roots.append(Path.home() / '.local' / 'share' / 'roblox-animation-runtime' / 'codex-runtime' / 'huggingface' / 'hub')
    seen = set()
    for r in roots:
        m = r / 'models--hexgrad--Kokoro-82M' / 'snapshots'
        if m.is_dir():
            for snap in sorted(m.iterdir()):
                vd = snap / 'voices'
                if vd.is_dir():
                    rp = str(vd.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        candidates.append(vd)
    return candidates


def cached_kokoro_speakers() -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for vd in _find_kokoro_voice_cache_dirs():
        for pt in vd.glob('*.pt'):
            if pt.stem not in found and pt.stat().st_size > 1000:
                found[pt.stem] = pt
    return found


def profile_ready(profile: Dict[str, Any], cached_speakers: Optional[Dict[str, Path]] = None) -> bool:
    if profile.get('provider') != 'kokoro':
        return False
    sp = cached_speakers if cached_speakers is not None else cached_kokoro_speakers()
    blend = profile.get('blend')
    if blend:
        return all(k in sp for k in blend.keys())
    return profile.get('speaker_id') in sp


def profile_spec_hash(profile: Dict[str, Any]) -> str:
    payload = {
        'id': profile.get('id'),
        'provider': profile.get('provider'),
        'source_kind': profile.get('source_kind'),
        'speaker_id': profile.get('speaker_id'),
        'blend': profile.get('blend'),
        'post_fx': profile.get('post_fx'),
        'model_revision': profile.get('model_revision'),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf8')).hexdigest()[:16]


def list_profiles(
    locale: Optional[str] = None,
    group: Optional[str] = None,
    role: Optional[str] = None,
    ready_only: bool = False,
    catalog_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    cat = load_catalog(catalog_path)
    cached = cached_kokoro_speakers()
    out = []
    for p in cat.get('profiles', []):
        item = dict(p)
        item['ready'] = profile_ready(item, cached)
        item['spec_hash'] = profile_spec_hash(item)
        if locale and item.get('locale', '').lower() != locale.lower():
            continue
        if group and item.get('group', '').lower() != group.lower():
            continue
        if role and role.lower() not in item.get('role', '').lower() and role.lower() not in item.get('timbre', '').lower():
            continue
        if ready_only and not item['ready']:
            continue
        out.append(item)
    return out


def healthcheck(check_cache: bool = True) -> Dict[str, Any]:
    cat = load_catalog()
    cached = cached_kokoro_speakers() if check_cache else {}
    profiles = cat.get('profiles', [])
    ready_n = sum(1 for p in profiles if profile_ready(p, cached))
    pretrained_n = sum(1 for p in profiles if p.get('source_kind') == 'kokoro_pretrained_speaker')
    blend_n = sum(1 for p in profiles if p.get('source_kind') == 'kokoro_tensor_blend')
    try:
        import kokoro
        kokoro_ver = getattr(kokoro, '__version__', 'installed')
        kokoro_ok = True
    except Exception:
        kokoro_ver = None
        kokoro_ok = False
    return {
        'backend': 'kokoro',
        'kokoro_installed': kokoro_ok,
        'kokoro_version': kokoro_ver,
        'model_repo': cat.get('model_repo'),
        'model_revision': cat.get('model_revision'),
        'total_profiles': len(profiles),
        'unique_pretrained_speakers': pretrained_n,
        'unique_tensor_blend_designs': blend_n,
        'cached_speaker_tensors': len(cached),
        'ready_profiles': ready_n,
        'supported_locales': sorted({p.get('locale', 'en-US') for p in profiles}),
        'ok': kokoro_ok and ready_n > 0,
    }


def resolve_voice(
    role_or_id: str,
    language: str = 'en-US',
    emotion: Optional[str] = None,
    preferences: Optional[Dict[str, Any]] = None,
    catalog_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Resolve a profile ID (`RBX-*`), direct Kokoro speaker ID (`am_puck`), or semantic role."""
    prefs = preferences or {}
    cat = load_catalog(catalog_path)
    profiles = cat.get('profiles', [])
    cached = cached_kokoro_speakers()
    by_id = {p['id']: p for p in profiles}
    by_speaker = {p['speaker_id']: p for p in profiles if p.get('source_kind') == 'kokoro_pretrained_speaker'}

    # 1. Explicit user override
    if role_or_id in prefs:
        role_or_id = prefs[role_or_id]

    # 2. Exact catalog profile ID (e.g. RBX-YM-02)
    if role_or_id in by_id:
        p = dict(by_id[role_or_id])
        p['ready'] = profile_ready(p, cached)
        p['spec_hash'] = profile_spec_hash(p)
        p['resolution'] = 'catalog_id'
        return p

    # 2b. R2 curated role aliases (e.g. RBX-NARRATOR-01, RBX-BOY-01..03, RBX-GIRL-01..03)
    r2_roles = cat.get('r2_curated_roles') or {}
    if role_or_id in r2_roles:
        meta = r2_roles[role_or_id]
        tid = meta['target_id']
        if tid not in by_id:
            raise ValueError(f'Curated role {role_or_id} points to missing target_id {tid}')
        p = dict(by_id[tid])
        p['alias_id'] = role_or_id
        p['r2_intended_tone'] = meta.get('intended_tone', '')
        p['ready'] = profile_ready(p, cached)
        p['spec_hash'] = profile_spec_hash(p)
        p['resolution'] = 'r2_curated_role'
        return p

    # 3. Direct legacy Kokoro speaker ID (e.g. af_heart, am_puck)
    if role_or_id in by_speaker:
        p = dict(by_speaker[role_or_id])
        p['ready'] = profile_ready(p, cached)
        p['spec_hash'] = profile_spec_hash(p)
        p['resolution'] = 'legacy_speaker_id'
        return p
    if role_or_id in cached or (len(role_or_id) >= 4 and role_or_id[:2] in ('af', 'am', 'bf', 'bm') and '_' in role_or_id):
        lang_code = role_or_id[0] if role_or_id[0] in ('a', 'b') else 'a'
        return {
            'id': role_or_id,
            'group': 'legacy',
            'role': 'direct',
            'locale': 'en-GB' if lang_code == 'b' else 'en-US',
            'lang_code': lang_code,
            'provider': 'kokoro',
            'source_kind': 'kokoro_pretrained_speaker',
            'speaker_id': role_or_id,
            'blend': None,
            'model_revision': cat.get('model_revision'),
            'license': 'Apache-2.0',
            'default_speed': 1.0,
            'speed_range': [0.85, 1.25],
            'timing_quality': 'native_kokoro',
            'ready': role_or_id in cached,
            'spec_hash': hashlib.sha256(f'direct:{role_or_id}'.encode('utf8')).hexdigest()[:16],
            'resolution': 'legacy_direct',
        }

    # 4. Semantic role lookup (reject unsupported languages cleanly)
    supported_langs = {p.get('locale', 'en-US').lower() for p in profiles}
    if language and language.lower() not in supported_langs and language.lower() not in ('en', 'en-us', 'en-gb'):
        raise ValueError(f'Unsupported locale "{language}" for Kokoro catalog (supported: {sorted(supported_langs)})')

    q = str(role_or_id or '').lower().replace(' ', '_')
    scored = []
    for p in profiles:
        if language and language.lower() in supported_langs and p.get('locale', '').lower() != language.lower():
            continue
        score = 0
        if p.get('role', '').lower() == q:
            score += 10
        elif q in p.get('role', '').lower():
            score += 6
        if q in p.get('group', '').lower():
            score += 4
        if q in p.get('timbre', '').lower():
            score += 3
        if emotion and emotion.lower() in (p.get('role', '') + ' ' + p.get('timbre', '')).lower():
            score += 2
        if score > 0:
            if profile_ready(p, cached):
                score += 1
            scored.append((score, p['id'], p))
    if not scored:
        raise KeyError(f'No voice profile matches "{role_or_id}" for locale "{language}"')
    scored.sort(key=lambda x: (-x[0], x[1]))
    best = dict(scored[0][2])
    best['ready'] = profile_ready(best, cached)
    best['spec_hash'] = profile_spec_hash(best)
    best['resolution'] = 'semantic_role'
    return best


def load_voice_tensor(profile: Dict[str, Any], pipeline) -> Any:
    """Load either a pretrained speaker tensor or deterministic weighted multi-speaker blend tensor."""
    blend = profile.get('blend')
    if not blend:
        return pipeline.load_single_voice(profile['speaker_id'])
    total_w = sum(float(w) for w in blend.values())
    if total_w <= 0:
        raise ValueError(f'Invalid blend weights for profile {profile.get("id")}: {blend}')
    acc = None
    for spk, w in sorted(blend.items()):
        t = pipeline.load_single_voice(spk)
        wt = float(w) / total_w
        acc = (t * wt) if acc is None else (acc + t * wt)
    return acc


def apply_profile_post_fx(audio: np.ndarray, profile: Dict[str, Any], sr: int = SR) -> np.ndarray:
    """Apply optional subtle character DSP (only for explicitly tagged non-human profiles like robot)."""
    fx = profile.get('post_fx')
    if fx == 'robot_subtle':
        a = np.asarray(audio, np.float32).reshape(-1)
        t = np.arange(len(a), dtype=np.float32) / float(sr)
        # Subtle clean vocoder-like metallic ring + narrow bandpass sheen, keeping 100% intelligibility
        mod = 0.78 * a + 0.22 * (a * np.sin(2.0 * np.pi * 165.0 * t))
        bp = sosfilt(butter(2, [220, 4800], 'bandpass', fs=sr, output='sos'), mod)
        out = 0.55 * mod + 0.45 * bp
        pk = float(np.abs(out).max() or 1.0)
        if pk > 0.95:
            out = out * (0.95 / pk)
        return out.astype(np.float32)
    return np.asarray(audio, np.float32).reshape(-1)


def normalize_word_timing(
    words: List[Any],
    shot_idx: int = 0,
    speaker: str = '',
    voice_id: str = '',
    provenance: str = 'native_kokoro',
    offset_s: float = 0.0,
) -> List[Dict[str, Any]]:
    out = []
    for item in words:
        if isinstance(item, dict):
            w = str(item.get('word', item.get('w', '')))
            s = float(item.get('start', item.get('s', 0.0))) + offset_s
            e = float(item.get('end', item.get('e', s + 0.04))) + offset_s
            prov = str(item.get('provenance', provenance))
        else:
            w = str(item[0])
            s = float(item[1]) + offset_s
            e = float(item[2]) + offset_s
            prov = provenance
        e = max(s + 0.02, e)
        out.append({
            'word': w,
            'start': round(s, 3),
            'end': round(e, 3),
            'shot_idx': int(shot_idx),
            'speaker': str(speaker or ''),
            'voice_id': str(voice_id or ''),
            'provenance': prov,
        })
    return out


def estimate_acoustic_metrics(audio: np.ndarray, sr: int = SR) -> Dict[str, Any]:
    """Compute objective acoustic measurements (duration, RMS, peak, F0 mean, spectral centroid)."""
    a = np.asarray(audio, np.float64).reshape(-1)
    n = len(a)
    dur = n / float(sr) if sr > 0 else 0.0
    if n == 0 or not np.all(np.isfinite(a)):
        return {'duration_s': round(dur, 3), 'finite': False, 'peak': 0.0, 'active_rms_db': -99.0, 'f0_mean_hz': 0.0, 'centroid_hz': 0.0}
    pk = float(np.abs(a).max())
    win = max(1, int(0.04 * sr))
    nb = n // win
    if nb > 0:
        blks = np.sqrt(np.mean(a[:nb * win].reshape(nb, win) ** 2, axis=1) + 1e-12)
        thr = max(pk * 10 ** (-32.0 / 20.0), 1e-5)
        act = blks[blks > thr]
        rms = float(np.sqrt(np.mean((act if len(act) else blks) ** 2)))
    else:
        rms = float(np.sqrt(np.mean(a ** 2) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms, 1e-12)))

    # Autocorrelation F0 estimate over voiced frames (65 Hz - 380 Hz)
    f0s = []
    hop = max(1, int(0.02 * sr))
    fl = max(1, int(0.04 * sr))
    lag_min = max(1, int(sr / 380.0))
    lag_max = min(fl - 2, int(sr / 65.0))
    for i in range(0, max(0, n - fl), hop):
        fr = a[i:i + fl]
        e = float(np.mean(fr * fr))
        if e < (rms * 0.35) ** 2:
            continue
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, mode='full')[fl - 1:]
        if ac[0] <= 1e-12 or lag_max <= lag_min:
            continue
        seg = ac[lag_min:lag_max]
        idx = int(np.argmax(seg))
        if seg[idx] / ac[0] >= 0.35:
            f0s.append(sr / float(lag_min + idx))
    f0_mean = float(np.median(f0s)) if f0s else 0.0

    # Spectral centroid
    spec = np.abs(np.fft.rfft(a))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    denom = float(spec.sum())
    centroid = float((spec * freqs).sum() / denom) if denom > 1e-12 else 0.0
    return {
        'duration_s': round(dur, 3),
        'finite': True,
        'peak': round(pk, 5),
        'active_rms_db': round(rms_db, 2),
        'f0_mean_hz': round(f0_mean, 1),
        'centroid_hz': round(centroid, 1),
    }


def detect_unintended_sibilant_tail(audio: np.ndarray, text: str, sr: int = SR) -> Dict[str, Any]:
    """Detect unintended high-frequency trailing sibilance (e.g. phantom /s/ after 'alone.').

    Checks words whose final orthographic letter/digraph is NOT a sibilant/fricative/affricate
    for a sustained (>70ms) high-frequency (>3.5kHz) noise burst with high ZCR (>0.25) at tail.
    """
    from scipy import signal as _sig
    import re as _re

    clean = _re.sub(r"[^a-zA-Z'\s]", '', str(text or '')).strip().lower()
    last_word = clean.split()[-1] if clean.split() else ''
    expects_sibilant = bool(_re.search(r'(s|z|x|sh|ch|ce|se|ze|ge|ts|ds|f|fe|th|t|k|p)$', last_word))
    a = np.asarray(audio, np.float64).reshape(-1)
    if len(a) < int(0.16 * sr):
        return {'last_word': last_word, 'expects_sibilant': expects_sibilant, 'flagged': False, 'tail_hf_ratio': 0.0, 'tail_zcr': 0.0}
    nz = np.where(np.abs(a) > 0.008)[0]
    if not len(nz):
        return {'last_word': last_word, 'expects_sibilant': expects_sibilant, 'flagged': False, 'tail_hf_ratio': 0.0, 'tail_zcr': 0.0}
    end_i = int(nz[-1]) + 1
    win_n = int(0.04 * sr)
    sibilant_windows = 0
    max_hf = 0.0
    max_zcr = 0.0
    for off_ms in (120, 80, 40):
        i0 = max(0, end_i - int(off_ms * sr / 1000))
        i1 = max(i0 + 32, end_i - int((off_ms - 40) * sr / 1000))
        seg = a[i0:i1]
        if len(seg) < 32:
            continue
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        zcr = float(np.mean(np.abs(np.diff(np.sign(seg))) > 0))
        f_arr, pxx = _sig.welch(seg, fs=sr, nperseg=min(256, len(seg)))
        hf = float(pxx[(f_arr >= 3500) & (f_arr <= 11000)].sum()) / (float(pxx.sum()) + 1e-12)
        max_hf = max(max_hf, hf)
        max_zcr = max(max_zcr, zcr)
        if rms > 0.012 and hf >= 0.72 and zcr >= 0.25:
            sibilant_windows += 1
    flagged = (not expects_sibilant) and (sibilant_windows >= 2)
    return {
        'last_word': last_word,
        'expects_sibilant': expects_sibilant,
        'sibilant_windows_40ms': sibilant_windows,
        'tail_hf_ratio': round(max_hf, 3),
        'tail_zcr': round(max_zcr, 3),
        'flagged': flagged,
    }


def validate_voice_artifact(wav_path: str, words_path: Optional[str] = None) -> Tuple[bool, Dict[str, Any]]:
    """Validate WAV finiteness, nonzero speech energy, and optional monotonic word timings."""
    errors: List[str] = []
    if not os.path.exists(wav_path):
        return False, {'errors': [f'Missing WAV: {wav_path}']}
    try:
        sr, raw = wavfile.read(wav_path)
    except Exception as exc:
        return False, {'errors': [f'WAV read failed: {exc}']}
    if raw.dtype == np.int16:
        a = raw.astype(np.float64) / 32768.0
    elif raw.dtype == np.int32:
        a = raw.astype(np.float64) / 2147483648.0
    else:
        a = raw.astype(np.float64)
    if a.ndim > 1:
        a = a.mean(axis=1)
    metrics = estimate_acoustic_metrics(a, sr=sr)
    if not metrics['finite']:
        errors.append('Non-finite audio samples (NaN/Inf)')
    if metrics['duration_s'] <= 0.05:
        errors.append(f'Audio too short: {metrics["duration_s"]}s')
    if metrics['active_rms_db'] < -52.0 or metrics['peak'] < 1e-4:
        errors.append(f'Audio appears silent (active_rms_db={metrics["active_rms_db"]}, peak={metrics["peak"]})')

    word_count = 0
    if words_path:
        if not os.path.exists(words_path):
            errors.append(f'Missing words file: {words_path}')
        else:
            ws = json.loads(Path(words_path).read_text(encoding='utf8'))
            word_count = len(ws)
            prev_s = -1e-6
            for idx, item in enumerate(ws):
                s = float(item['start'] if isinstance(item, dict) else item[1])
                e = float(item['end'] if isinstance(item, dict) else item[2])
                if not (math.isfinite(s) and math.isfinite(e)):
                    errors.append(f'Word {idx} has non-finite timestamp')
                    break
                if e < s - 1e-4 or s < prev_s - 0.02:
                    errors.append(f'Word {idx} non-monotonic ({s}..{e}, prev={prev_s})')
                    break
                prev_s = s
    metrics['sample_rate'] = int(sr)
    metrics['word_count'] = word_count
    metrics['errors'] = errors
    return len(errors) == 0, metrics


if __name__ == '__main__':
    print(json.dumps(healthcheck(), indent=2))
