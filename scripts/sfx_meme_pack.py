#!/usr/bin/env python3
"""Private Intake, Strict Validation, Rights Gate, Promotion & Semantic Selector
for User-Supplied Roblox Viral Meme SFX Packs (ROBLOX-SKILL-01.R2.A4.R1 Section 5A).

Design Guarantees:
  - Raw supplied ZIP and extracted diagnostic MP3s live strictly under private
    `${BLOX_RUNTIME_ROOT}/user_imports/<pack_name>/<zip_sha256>/` — NEVER in public Git
    and NEVER in normal production `sfx_packs/` until explicit verified promotion.
  - Strictly validates central directory before extraction (member cap, expanded size cap,
    no traversal/absolute paths/symlinks/encrypted/nested archives/executables/case collisions).
  - Strictly decodes every MP3 via `ffmpeg -v error -xerror` + `ffprobe` (reproduces decoder
    packet errors such as `005_rizz.mp3` truthfully; never hides or silently transcodes corrupt files).
  - Every imported item starts `RIGHTS_UNVERIFIED` or `RIGHTS_BLOCKED` (for recognizable third-party
    game/film/music/brand recordings). No item enters normal production `find_sfx` or mixer
    unless explicitly promoted via `promote_meme_asset` with verifiable rights evidence.
"""
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import runtime_paths

SR = 48000
EXPECTED_REFERENCE_ZIP_SHA256 = '6bc7537a2b2ca03eab97b52044f7b94c514299f04eb983b3a5c8a98fc1bb2e4d'
EXPECTED_CATEGORY_COUNTS = {
    'voice_reactions': 17,
    'screams_laughs': 10,
    'impacts_reveals': 14,
    'fails_transitions': 9,
}

# Known third-party IP / game / film / music / brand scrutiny items (Section 5A)
_THIRD_PARTY_IP_REASONS: Dict[str, Tuple[str, bool]] = {
    '012_dexter_meme.mp3': ('Possible TV/film copyrighted dialogue/music ("Dexter") — unverified third-party IP', True),
    '014_among_us_role_reveal.mp3': ('Possible copyrighted game audio ("Among Us" / Innersloth) — unverified third-party IP', False),
    '015_ill_kick_your_butt.mp3': ('Possible copyrighted voice/game reference ("Smash Bros") — unverified third-party IP', False),
    '026_roblox_oof.mp3': ('Recognizable proprietary game audio ("Roblox Oof" / Tommy Tallarico Studios) — rights restricted', False),
    '027_lego_die.mp3': ('Recognizable copyrighted game audio ("LEGO Star Wars" death sound) — unverified third-party IP', False),
    '030_capcut_explosion.mp3': ('Proprietary app/library clip ("CapCut") — unverified redistribution/sync license', False),
    '033_undertaker_bell.mp3': ('Possible WWE / broadcast copyrighted audio ("The Undertaker") — unverified third-party IP', False),
    '035_apple_pay.mp3': ('Proprietary trademark/UI sound ("Apple Pay" / Apple Inc.) — rights restricted', False),
    '036_iphone_notification.mp3': ('Proprietary OS notification tone ("iPhone" / Apple Inc.) — rights restricted', False),
    '037_windows_error.mp3': ('Proprietary OS sound ("Windows Error" / Microsoft) — rights restricted', False),
    '038_illuminati_confirmed.mp3': ('Recognizable copyrighted TV theme ("X-Files" / Mark Snow) — music rights restricted', True),
    '039_romance_sting.mp3': ('Possible copyrighted musical excerpt ("Romance") — music rights unverified', True),
    '042_spongebob_fail.mp3': ('Recognizable TV copyrighted audio ("SpongeBob SquarePants" / Viacom) — rights restricted', False),
    '048_spiderman_meme_song.mp3': ('Recognizable copyrighted film/TV music ("Spider-Man") — music rights restricted', True),
    '049_horror_meme_music.mp3': ('Recognizable musical clip (11.4s horror track) — music rights unverified', True),
    '050_its_time_mariah_carey.mp3': ('Recognizable copyrighted commercial vocal recording (Mariah Carey) — music rights restricted', True),
}

# Content review flags (Section 5A)
_CONTENT_FLAG_RULES: Dict[str, List[str]] = {
    '009_oh_my_god_bro_oh_hell_nah.mp3': ['extended_speech', 'profanity_review'],
    '010_shut_up_mom.mp3': ['extended_speech', 'insult_review'],
    '012_dexter_meme.mp3': ['extended_speech', 'music_like'],
    '015_ill_kick_your_butt.mp3': ['extended_speech', 'insult_review'],
    '020_oh_no_no_no_laugh.mp3': ['extended_speech'],
    '021_chicken_screaming.mp3': ['distress_scream', 'loud_shock'],
    '022_aaaa_lutador_scream.mp3': ['distress_scream', 'loud_shock'],
    '023_aaaaaaaa_bird_scream.mp3': ['distress_scream', 'loud_shock'],
    '024_psycho_scream.mp3': ['distress_scream', 'loud_shock'],
    '031_gunshot.mp3': ['violence_gunshot', 'loud_shock'],
    '032_bone_crack.mp3': ['violence_body_horror'],
    '045_long_brain_fart.mp3': ['crude_humor', 'extended_duration'],
    '046_fart.mp3': ['crude_humor'],
    '047_slip_fart.mp3': ['crude_humor'],
    '048_spiderman_meme_song.mp3': ['extended_duration', 'music_like'],
    '049_horror_meme_music.mp3': ['extended_duration', 'music_like'],
    '050_its_time_mariah_carey.mp3': ['music_like'],
    '038_illuminati_confirmed.mp3': ['music_like'],
    '039_romance_sting.mp3': ['music_like'],
}

# Initial semantic tagging suggestions (NOT automatic approvals)
_SEMANTIC_SUGGESTIONS: Dict[str, Tuple[List[str], str]] = {
    '001_faaah.mp3': (['surprise', 'reaction', 'comedy', 'shock'], 'surprise/comedy_reaction'),
    '002_bruh.mp3': (['confusion', 'deadpan', 'bruh', 'comedy', 'reaction'], 'confusion/deadpan_reaction'),
    '003_get_out.mp3': (['surprise', 'rejection', 'comedy', 'reaction'], 'surprise/comedy_dismissal'),
    '004_erm_what_the_sigma.mp3': (['confusion', 'awkward', 'comedy', 'reaction'], 'awkward_confusion'),
    '005_rizz.mp3': (['rizz', 'smug', 'reaction', 'comedy'], 'smug_reaction (corrupt_source)'),
    '006_anime_wow.mp3': (['amazement', 'celebration', 'wow', 'wonder'], 'amazement/celebration'),
    '007_huh_cat.mp3': (['confusion', 'huh', 'question', 'comedy', 'short'], 'confusion_short'),
    '008_oh_my_god.mp3': (['shock', 'surprise', 'reaction'], 'shock_reaction'),
    '011_meow.mp3': (['cute', 'cat', 'comedy', 'short'], 'cute_comedy_beat'),
    '013_emotional_damage.mp3': (['burn', 'roast', 'comedy', 'surprise'], 'comedy_burn_reaction'),
    '014_among_us_role_reveal.mp3': (['mystery', 'reveal', 'suspense', 'sting'], 'mystery_reveal_sting'),
    '016_yaaay.mp3': (['celebration', 'cheer', 'amazement'], 'celebration'),
    '018_cat_laugh.mp3': (['slapstick', 'laugh', 'comedy'], 'slapstick_laugh'),
    '019_baby_laughing.mp3': (['laugh', 'comedy'], 'comedy_laugh'),
    '021_chicken_screaming.mp3': (['slapstick', 'scream', 'panic'], 'slapstick_panic'),
    '025_shocked.mp3': (['shock', 'surprise', 'gasp', 'reaction'], 'surprise_reaction'),
    '026_roblox_oof.mp3': (['fail', 'hit', 'oof', 'game'], 'game_hit_fail'),
    '027_lego_die.mp3': (['fail', 'shatter', 'game'], 'game_shatter_fail'),
    '028_vine_boom.mp3': (['impact', 'reveal', 'boom', 'dramatic', 'suspense'], 'reveal/impact_boom'),
    '029_metal_pipe_clang.mp3': (['impact', 'clang', 'slapstick', 'metal'], 'slapstick_metal_impact'),
    '030_capcut_explosion.mp3': (['impact', 'explosion', 'reveal'], 'reveal/explosion_impact'),
    '033_undertaker_bell.mp3': (['ominous', 'bell', 'doom', 'suspense'], 'ominous_bell_reveal'),
    '034_ding.mp3': (['positive', 'discovery', 'ding', 'idea', 'correct'], 'positive_discovery'),
    '035_apple_pay.mp3': (['positive', 'confirm', 'chime', 'payment'], 'confirm_chime'),
    '036_iphone_notification.mp3': (['notification', 'alert', 'ping'], 'notification_alert'),
    '037_windows_error.mp3': (['confusion', 'error', 'glitch', 'fail'], 'confusion/error_glitch'),
    '040_dj_airhorn.mp3': (['hype', 'airhorn', 'celebration', 'comedy'], 'hype_horn'),
    '042_spongebob_fail.mp3': (['failure', 'comic_reversal', 'fail'], 'failure/comic_reversal'),
    '043_buzzer_wrong_answer.mp3': (['failure', 'wrong', 'buzzer', 'comic_reversal'], 'failure/wrong_answer'),
    '044_sad_trombone.mp3': (['failure', 'sad_trombone', 'comic_reversal'], 'failure/comic_reversal'),
}

PROMOTABLE_LICENSES = {
    'CC0',
    'CC0-1.0',
    'MIT',
    'MIT-original-procedural',
    'MIT-synthesized-royalty-free',
    'PUBLIC-DOMAIN',
    'OWNER-LICENSED-UGC',
    'ROYALTY-FREE-VERIFIED',
}


def runtime_root(override: Optional[Path] = None) -> Path:
    return runtime_paths.resolve_runtime_root(override)


def ensure_within(path: Path, root: Path) -> Path:
    """Resolve both path and root (including symlinks/junctions) and enforce strict containment."""
    return runtime_paths.ensure_within(path, root)


@contextmanager
def runtime_lock(lock_path: Path):
    with runtime_paths.file_lock(lock_path):
        yield


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()


def _write_atomic_json(path: Path, obj: Any) -> Path:
    return runtime_paths.write_atomic_json(path, obj)


def inspect_zip_safety(
    zip_path: Path,
    max_members: int = 100,
    max_expanded_bytes: int = 64 * 1024 * 1024,
    allowed_exts: Optional[set] = None,
) -> Dict[str, Any]:
    """Audit ZIP central directory BEFORE extraction for traversal, symlinks, bombs, case collisions & bad types."""
    zp = Path(zip_path)
    if not zp.is_file():
        raise FileNotFoundError(f'ZIP archive not found: {zp}')
    if allowed_exts is None:
        allowed_exts = {'.mp3', '.txt', '.csv'}
    disallowed_nested_or_exec = {'.zip', '.tar', '.gz', '.7z', '.rar', '.sh', '.py', '.exe', '.bat', '.cmd', '.js', '.html', '.htm', '.dylib', '.so', '.dll'}

    errors: List[str] = []
    members = []
    total_uncomp = 0
    seen_lower = set()
    with zipfile.ZipFile(zp, 'r') as zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            errors.append(f'Too many archive members: {len(infos)} > {max_members}')
        for info in infos:
            name = info.filename
            if info.flag_bits & 0x1:
                errors.append(f'Encrypted zip entry rejected: {name}')
            try:
                runtime_paths.validate_relative_segment(name, reject_reserved_windows=True)
            except ValueError as ve:
                errors.append(str(ve))
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                errors.append(f'Symlink entry rejected: {name}')
            if mode in (0o020000, 0o060000, 0o010000):
                errors.append(f'Device/FIFO entry rejected: {name}')
            norm_lower = name.replace('\\', '/').rstrip('/').casefold()
            if norm_lower in seen_lower:
                errors.append(f'Duplicate/case-collision entry rejected: {name}')
            seen_lower.add(norm_lower)
            total_uncomp += int(info.file_size)
            if not info.is_dir():
                if info.compress_size > 0 and info.file_size > 2 * 1024 * 1024:
                    ratio = float(info.file_size) / float(info.compress_size)
                    if ratio > 150.0:
                        errors.append(f'Suspicious zip compression ratio ({ratio:.1f}x) rejected: {name}')
                ext = Path(name).suffix.lower()
                if ext in disallowed_nested_or_exec:
                    errors.append(f'Disallowed executable/nested-archive entry rejected: {name}')
                elif ext not in allowed_exts:
                    errors.append(f'Unexpected file extension rejected: {name} ({ext})')
                members.append({'name': name, 'size': int(info.file_size), 'ext': ext})
        if total_uncomp > max_expanded_bytes:
            errors.append(f'Expanded archive size {total_uncomp} > cap {max_expanded_bytes}')
    if errors:
        raise ValueError('Unsafe ZIP rejected: ' + '; '.join(errors))
    return {
        'ok': True,
        'member_count': len(infos),
        'file_count': len(members),
        'total_uncompressed_bytes': total_uncomp,
        'members': members,
    }


def strict_probe_and_decode(path: Path) -> Dict[str, Any]:
    """Run ffprobe + strict `ffmpeg -v error -xerror` full decode to 48kHz stereo f32le PCM."""
    import sfx_registry as _reg
    p = Path(path)
    ffmpeg = os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg'
    ffprobe = os.environ.get('FFPROBE') or shutil.which('ffprobe') or 'ffprobe'

    if not p.is_file():
        return {'decode_ok': False, 'reason': 'missing_file', 'stderr': ''}

    # 1. ffprobe stream/format metadata
    pr = subprocess.run(
        [ffprobe, '-v', 'error', '-show_entries',
         'format=format_name,duration,size,bit_rate:stream=codec_type,codec_name,sample_rate,channels,duration',
         '-of', 'json', str(p)],
        capture_output=True, text=True, timeout=30,
    )
    if pr.returncode != 0:
        return {'decode_ok': False, 'reason': f'ffprobe_failed: {pr.stderr.strip()[:200]}', 'stderr': pr.stderr.strip()}
    try:
        pinfo = json.loads(pr.stdout or '{}')
    except Exception as exc:
        return {'decode_ok': False, 'reason': f'ffprobe_json_error: {exc}', 'stderr': pr.stderr.strip()}
    astreams = [s for s in (pinfo.get('streams') or []) if s.get('codec_type') == 'audio']
    if not astreams:
        return {'decode_ok': False, 'reason': 'no_audio_stream', 'stderr': pr.stderr.strip()}
    ast = astreams[0]

    # 2. Strict full decode (`-v error -xerror`) — catches truncated/corrupt packets like 005_rizz.mp3!
    dec = subprocess.run(
        [ffmpeg, '-v', 'error', '-xerror', '-i', str(p), '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'],
        capture_output=True, timeout=60,
    )
    err_txt = dec.stderr.decode('utf8', errors='replace').strip()
    if dec.returncode != 0 or err_txt:
        return {
            'decode_ok': False,
            'reason': f'strict_xerror_decode_failed(rc={dec.returncode}): {err_txt[:220]}',
            'stderr': err_txt,
            'codec': ast.get('codec_name'),
            'source_sample_rate': int(ast.get('sample_rate') or 0),
            'source_channels': int(ast.get('channels') or 0),
            'probe_duration_s': round(float((pinfo.get('format') or {}).get('duration') or ast.get('duration') or 0.0), 4),
        }

    arr = np.frombuffer(dec.stdout, dtype=np.float32).astype(np.float64)
    if len(arr) % 2 == 1:
        arr = arr[:-1]
    if len(arr) < 64:
        return {'decode_ok': False, 'reason': 'decoded_pcm_empty', 'stderr': ''}
    pcm = arr.reshape(-1, 2)
    an = _reg.analyze_audio(pcm, sr=SR)
    if not an.get('valid'):
        return {
            'decode_ok': False,
            'reason': f'audio_invalid({an.get("reason")})',
            'stderr': '',
            'codec': ast.get('codec_name'),
            'source_sample_rate': int(ast.get('sample_rate') or 0),
            'source_channels': int(ast.get('channels') or 0),
            'actual_duration_s': an.get('duration_s'),
        }

    pcm_i16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)
    pcm_sha = hashlib.sha256(pcm_i16.tobytes()).hexdigest()
    return {
        'decode_ok': True,
        'reason': '',
        'stderr': '',
        'codec': ast.get('codec_name'),
        'source_sample_rate': int(ast.get('sample_rate') or 0),
        'source_channels': int(ast.get('channels') or 0),
        'probe_duration_s': round(float((pinfo.get('format') or {}).get('duration') or an['duration_s']), 4),
        'actual_duration_s': an['duration_s'],
        'onset_s': an['onset_s'],
        'rms_db': an['rms_db'],
        'peak_db': an['peak_db'],
        'audio_fp': an['audio_fp'],
        'pcm_sha256': pcm_sha,
    }


def verify_meme_rights(asset: Dict[str, Any], usage_context: str = 'monetized_ugc') -> Tuple[bool, str, List[str]]:
    """Fail-closed rights gate for user-supplied meme assets."""
    reasons: List[str] = []
    if not asset.get('decode_ok'):
        reasons.append(f"Strict decode failed: {asset.get('decode_error') or 'invalid_audio'}")
        return False, 'DECODE_FAILED', reasons
    if asset.get('hash_mismatch'):
        reasons.append('SHA-256 mismatch vs SOURCES.csv or stored digest')
        return False, 'HASH_MISMATCH', reasons

    rstat = str(asset.get('rights_status') or 'RIGHTS_UNVERIFIED').upper()
    ev = asset.get('rights_evidence') or {}
    lic = str(ev.get('license') or asset.get('verified_license') or '').strip()
    allowed_ctx = set(ev.get('allowed_contexts') or [])
    if rstat == 'RIGHTS_CLEARED' and lic in PROMOTABLE_LICENSES:
        if not allowed_ctx or usage_context in allowed_ctx or 'all' in allowed_ctx:
            return True, 'READY_LOCAL_VERIFIED', []
        reasons.append(f'License {lic} does not cover usage_context={usage_context}')
        return False, 'RIGHTS_BLOCKED', reasons
    if rstat == 'RIGHTS_BLOCKED':
        reasons.append(str(asset.get('rights_reason') or 'Third-party IP / music rights blocked'))
        return False, 'RIGHTS_BLOCKED', reasons
    reasons.append(str(asset.get('rights_reason') or 'Unverified Myinstants provenance; no sync/monetization license on file'))
    return False, 'AUDITION_ONLY', reasons


def _load_base_fingerprints(base_catalog_path: Optional[Path] = None) -> Tuple[set, Dict[str, str]]:
    import sfx_registry as _reg
    cat = _reg.load_catalog(base_catalog_path)
    shas = set()
    fps: Dict[str, str] = {}
    for a in cat.get('assets', []):
        if a.get('sha256'):
            shas.add(a['sha256'])
        if a.get('audio_fp'):
            fps[a['audio_fp']] = a['id']
    return shas, fps


def import_user_meme_pack(
    zip_path: str,
    runtime_root_override: Optional[Path] = None,
    report_dir: Optional[Path] = None,
    pack_name: str = 'roblox_viral_meme_sounds',
    base_catalog_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Safely ingest, strictly validate, deduplicate, and rights-classify a user-supplied meme ZIP.

    Stores extracted originals privately in `${BLOX_RUNTIME_ROOT}/user_imports/<pack_name>/<zip_sha256>/`
    and updates `${BLOX_RUNTIME_ROOT}/audio_index/user_meme_inventory.json`. Never adds unverified clips
    to production `sfx_packs/` or `find_sfx`.
    """
    zp = Path(zip_path).expanduser().resolve()
    rt = runtime_root(runtime_root_override)
    safety = inspect_zip_safety(zp)
    zip_sha = _sha256_file(zp)
    matches_ref = (zip_sha == EXPECTED_REFERENCE_ZIP_SHA256)

    dest_root = rt / 'user_imports' / pack_name / zip_sha
    lock_p = rt / 'locks' / f'user_import_{pack_name}_{zip_sha[:12]}.lock'
    index_p = rt / 'audio_index' / 'user_meme_inventory.json'

    with runtime_lock(lock_p):
        dest_root.parent.mkdir(parents=True, exist_ok=True)
        marker = dest_root / '.import_complete'
        reused_extraction = False
        if marker.is_file() and (dest_root / 'roblox_viral_meme_sounds' / 'SOURCES.csv').is_file():
            reused_extraction = True
        else:
            stage = Path(tempfile.mkdtemp(prefix='.stg_', dir=str(dest_root.parent)))
            try:
                with zipfile.ZipFile(zp, 'r') as zf:
                    for info in zf.infolist():
                        target = ensure_within(stage / info.filename, stage)
                        t_io = runtime_paths.win_long_path(target)
                        if info.is_dir():
                            t_io.mkdir(parents=True, exist_ok=True)
                        else:
                            runtime_paths.win_long_path(target.parent).mkdir(parents=True, exist_ok=True)
                            with zf.open(info, 'r') as src, t_io.open('wb') as dst:
                                shutil.copyfileobj(src, dst)
                runtime_paths.win_long_path(stage / '.import_complete').write_text(
                    json.dumps({'zip_sha256': zip_sha, 'imported_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, indent=2),
                    encoding='utf8',
                )
                if dest_root.exists():
                    shutil.rmtree(runtime_paths.win_long_path(dest_root))
                runtime_paths.atomic_replace(stage, dest_root)
            except Exception:
                shutil.rmtree(runtime_paths.win_long_path(stage), ignore_errors=True)
                raise

        # Locate inner root (roblox_viral_meme_sounds/ or root)
        inner_root = dest_root / 'roblox_viral_meme_sounds'
        if not runtime_paths.win_long_path(inner_root).is_dir():
            inner_root = dest_root
        csv_path = runtime_paths.win_long_path(inner_root / 'SOURCES.csv')
        readme_path = runtime_paths.win_long_path(inner_root / 'README.txt')
        if not csv_path.is_file():
            raise ValueError(f'Missing SOURCES.csv in meme pack archive: {zp}')

        csv_text = csv_path.read_text(encoding='utf-8-sig')
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        req_cols = {'file', 'ten_am_thanh', 'url_nguon', 'thoi_luong_giay', 'nhom', 'ngay_tai', 'muc_tim_thay', 'giay_phep', 'sha256'}
        if not rows or not req_cols.issubset(set(rows[0].keys())):
            raise ValueError(f'Invalid SOURCES.csv schema; missing columns {sorted(req_cols - set(rows[0].keys() if rows else []))}')

        # Check all MP3s on disk vs CSV
        disk_mp3s = sorted(
            str(p.relative_to(inner_root).as_posix())
            for p in inner_root.rglob('*.mp3')
            if p.is_file() and not p.name.startswith('.')
        )
        csv_files = [str(r['file']).strip() for r in rows]
        if len(set(csv_files)) != len(csv_files):
            raise ValueError('Duplicate file paths in SOURCES.csv')
        missing_on_disk = sorted(set(csv_files) - set(disk_mp3s))
        extra_on_disk = sorted(set(disk_mp3s) - set(csv_files))

        # Preserve any previously promoted rights evidence for identical sha256
        prev_by_sha: Dict[str, Dict[str, Any]] = {}
        if index_p.is_file():
            try:
                old_inv = json.loads(index_p.read_text(encoding='utf8'))
                for old_r in old_inv.get('records') or []:
                    if old_r.get('promoted_to_production') and old_r.get('sha256'):
                        prev_by_sha[old_r['sha256']] = old_r
            except Exception:
                pass

        base_shas, base_fps = _load_base_fingerprints(base_catalog_path)
        seen_pack_sha: Dict[str, str] = {}
        seen_pack_fp: Dict[str, str] = {}
        cat_counts: Dict[str, int] = {}
        records: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        for idx, row in enumerate(rows, 1):
            rel = str(row['file']).strip()
            fpath = ensure_within(inner_root / rel, dest_root)
            cat = str(row['nhom']).strip()
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            asset_id = f'USER-MEME-{idx:03d}'
            fname = Path(rel).name
            expected_sha = str(row['sha256']).strip().lower()
            actual_sha = _sha256_file(fpath) if fpath.is_file() else ''
            hash_ok = bool(actual_sha and actual_sha == expected_sha)
            size_bytes = fpath.stat().st_size if fpath.is_file() else 0

            dec = strict_probe_and_decode(fpath) if fpath.is_file() else {'decode_ok': False, 'reason': 'missing_file'}
            decode_ok = bool(dec.get('decode_ok'))

            # Deduplication within pack & against 1471 base bank
            dup_of = None
            dup_kind = None
            if actual_sha and actual_sha in seen_pack_sha:
                dup_of, dup_kind = seen_pack_sha[actual_sha], 'exact_in_pack'
            elif actual_sha and actual_sha in base_shas:
                dup_of, dup_kind = 'BASE_LIBRARY', 'exact_vs_base'
            elif decode_ok and dec.get('audio_fp') in seen_pack_fp:
                dup_of, dup_kind = seen_pack_fp[dec['audio_fp']], 'near_in_pack'
            elif decode_ok and dec.get('audio_fp') in base_fps:
                dup_of, dup_kind = base_fps[dec['audio_fp']], 'near_vs_base'
            if actual_sha and actual_sha not in seen_pack_sha:
                seen_pack_sha[actual_sha] = asset_id
            if decode_ok and dec.get('audio_fp') and dec['audio_fp'] not in seen_pack_fp:
                seen_pack_fp[dec['audio_fp']] = asset_id

            # Rights classification (all 50 start RIGHTS_UNVERIFIED or RIGHTS_BLOCKED!)
            ip_entry = _THIRD_PARTY_IP_REASONS.get(fname)
            music_like = bool(ip_entry[1]) if ip_entry else False
            if ip_entry:
                rights_status = 'RIGHTS_BLOCKED'
                rights_reason = ip_entry[0]
            else:
                rights_status = 'RIGHTS_UNVERIFIED'
                rights_reason = 'Myinstants user upload; license listed as "chưa xác minh" (unverified); no sync/monetization clearance'

            # Content flags
            cflags = list(_CONTENT_FLAG_RULES.get(fname, []))
            name_blob = f'{fname} {row.get("ten_am_thanh", "")} {row.get("muc_tim_thay", "")}'.lower()
            if any(tok in name_blob for tok in ('music', 'song', 'theme', 'jingle', 'bgm')):
                cflags.append('music_like')
            if decode_ok and dec.get('peak_db') is not None and float(dec['peak_db']) >= -0.2:
                cflags.append('peaking_0db')
            if decode_ok and dec.get('rms_db') is not None and float(dec['rms_db']) < -32.0:
                cflags.append('very_quiet')
            if decode_ok and float(dec.get('actual_duration_s') or 0.0) > 10.0 and 'extended_duration' not in cflags:
                cflags.append('extended_duration')
            cflags = sorted(set(cflags))
            if 'music_like' in cflags:
                music_like = True

            sem_tags, suggested = _SEMANTIC_SUGGESTIONS.get(
                fname,
                ([cat, re.sub(r'^\d+_', '', Path(fname).stem)], f'context_review_required ({cat})'),
            )

            # Determine honest technical + rights status
            if not fpath.is_file():
                status = 'MISSING'
            elif not hash_ok:
                status = 'HASH_MISMATCH'
            elif not decode_ok:
                status = 'DECODE_FAILED'
            elif rights_status == 'RIGHTS_BLOCKED':
                status = 'RIGHTS_BLOCKED'
            else:
                status = 'AUDITION_ONLY'

            # Re-apply explicit verified promotion ONLY if exact bytes were previously promoted
            promoted = False
            promoted_path = None
            rights_evidence = None
            verified_license = ''
            prev = prev_by_sha.get(actual_sha)
            if prev and decode_ok and hash_ok and prev.get('rights_status') == 'RIGHTS_CLEARED':
                promoted = True
                promoted_path = prev.get('promoted_path')
                rights_status = 'RIGHTS_CLEARED'
                rights_evidence = prev.get('rights_evidence')
                verified_license = prev.get('verified_license', '')
                status = 'READY_LOCAL_VERIFIED'

            rec = {
                'id': asset_id,
                'pack_id': 'user_roblox_viral_memes',
                'pack_name': pack_name,
                'zip_sha256': zip_sha,
                'rel_path': rel,
                'filename': fname,
                'display_name': str(row['ten_am_thanh']).strip(),
                'pack_category': cat,
                'source_url': str(row['url_nguon']).strip(),
                'discovery_label': str(row['muc_tim_thay']).strip(),
                'source_date': str(row['ngay_tai']).strip(),
                'csv_license_claim': str(row['giay_phep']).strip(),
                'csv_duration_s': float(str(row['thoi_luong_giay']).replace(',', '.')),
                'expected_sha256': expected_sha,
                'sha256': actual_sha,
                'hash_match': hash_ok,
                'hash_mismatch': not hash_ok,
                'size_bytes': size_bytes,
                'local_path': str(fpath),
                'local_rel_path': runtime_paths.to_portable_relpath(fpath, rt) if fpath.is_file() else '',
                'promoted_path': promoted_path,
                'decode_ok': decode_ok,
                'decode_error': dec.get('reason', ''),
                'codec': dec.get('codec'),
                'source_sample_rate': dec.get('source_sample_rate'),
                'source_channels': dec.get('source_channels'),
                'actual_duration_s': dec.get('actual_duration_s', dec.get('probe_duration_s')),
                'onset_s': dec.get('onset_s'),
                'rms_db': dec.get('rms_db'),
                'peak_db': dec.get('peak_db'),
                'audio_fp': dec.get('audio_fp'),
                'pcm_sha256': dec.get('pcm_sha256'),
                'duplicate_of': dup_of,
                'duplicate_kind': dup_kind,
                'music_like': music_like,
                'content_flags': cflags,
                'semantic_tags': sem_tags,
                'suggested_usage': suggested,
                'rights_status': rights_status,
                'rights_reason': rights_reason,
                'rights_evidence': rights_evidence,
                'verified_license': verified_license,
                'promoted_to_production': promoted,
                'status': status,
                'human_listening_review': 'PENDING_HUMAN_REVIEW',
                'allowed_usage': 'production_monetized_ugc' if promoted else 'private_local_audition_only',
            }
            records.append(rec)
            if not decode_ok or not hash_ok:
                rejected.append({
                    'id': asset_id, 'rel_path': rel, 'status': status,
                    'sha256': actual_sha, 'expected_sha256': expected_sha,
                    'reason': rec['decode_error'] or ('hash_mismatch' if not hash_ok else ''),
                })

        summary = {
            'schema_version': '1.0',
            'imported_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'pack_name': pack_name,
            'zip_sha256': zip_sha,
            'matches_inspected_reference_sha': matches_ref,
            'expected_reference_sha256': EXPECTED_REFERENCE_ZIP_SHA256,
            'reused_existing_extraction': reused_extraction,
            'private_root': str(dest_root),
            'readme_present': readme_path.is_file(),
            'expected_records': 50,
            'imported_records': len(records),
            'hash_matched_count': sum(1 for r in records if r['hash_match']),
            'distinct_file_hashes': len(set(r['sha256'] for r in records if r['sha256'])),
            'strict_decode_valid_count': sum(1 for r in records if r['decode_ok']),
            'strict_decode_failed_count': sum(1 for r in records if not r['decode_ok']),
            'private_playable_count': sum(1 for r in records if r['decode_ok'] and r['hash_match']),
            'duplicates_in_pack_count': sum(1 for r in records if (r.get('duplicate_kind') or '').endswith('_in_pack')),
            'duplicates_vs_base_count': sum(1 for r in records if (r.get('duplicate_kind') or '').endswith('_vs_base')),
            'rights_cleared_count': sum(1 for r in records if r['rights_status'] == 'RIGHTS_CLEARED'),
            'rights_blocked_count': sum(1 for r in records if r['rights_status'] == 'RIGHTS_BLOCKED'),
            'rights_unverified_count': sum(1 for r in records if r['rights_status'] == 'RIGHTS_UNVERIFIED'),
            'promoted_production_count': sum(1 for r in records if r['promoted_to_production']),
            'music_like_flagged_count': sum(1 for r in records if r['music_like']),
            'content_flagged_count': sum(1 for r in records if r['content_flags']),
            'category_counts': cat_counts,
            'category_counts_match_expected': (cat_counts == EXPECTED_CATEGORY_COUNTS),
            'missing_on_disk': missing_on_disk,
            'extra_on_disk': extra_on_disk,
            'technical_import_gate': 'PASS' if (len(records) == 50 and not missing_on_disk and not extra_on_disk) else 'FAIL',
            'meme_production_availability_gate': 'PASS' if any(r['promoted_to_production'] for r in records) else 'BLOCKED_RIGHTS_UNVERIFIED',
        }

        inv_doc = {
            'schema_version': '1.0',
            'updated_utc': summary['imported_utc'],
            'packs': {zip_sha: summary},
            'summary': summary,
            'records': records,
            'rejected': rejected,
        }
        _write_atomic_json(index_p, inv_doc)

    if report_dir is not None:
        export_meme_pack_reports(inv_doc, Path(report_dir))
    return inv_doc


def export_meme_pack_reports(inv_doc: Dict[str, Any], report_dir: Path) -> Dict[str, str]:
    """Export MEME_PACK_IMPORT_REPORT.json, INVENTORY/RIGHTS/REJECTED CSVs, and MEME_SFX_PREVIEW.html."""
    import audio_preview
    rdir = Path(report_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    records = inv_doc.get('records') or []
    rejected = inv_doc.get('rejected') or []

    rep_json = rdir / 'MEME_PACK_IMPORT_REPORT.json'
    _write_atomic_json(rep_json, {
        'summary': inv_doc.get('summary'),
        'rejected': rejected,
        'failed_decode_ids': [r['id'] for r in records if not r.get('decode_ok')],
        'promoted_ids': [r['id'] for r in records if r.get('promoted_to_production')],
    })

    inv_csv = rdir / 'MEME_PACK_INVENTORY.csv'
    inv_fields = [
        'id', 'rel_path', 'display_name', 'pack_category', 'csv_duration_s', 'actual_duration_s',
        'codec', 'source_sample_rate', 'source_channels', 'onset_s', 'rms_db', 'peak_db',
        'size_bytes', 'sha256', 'hash_match', 'decode_ok', 'decode_error',
        'duplicate_of', 'duplicate_kind', 'status', 'rights_status', 'promoted_to_production',
        'music_like', 'content_flags', 'semantic_tags', 'suggested_usage', 'source_url', 'discovery_label',
    ]
    with inv_csv.open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=inv_fields)
        w.writeheader()
        for r in records:
            row = {k: r.get(k, '') for k in inv_fields}
            row['content_flags'] = ';'.join(r.get('content_flags') or [])
            row['semantic_tags'] = ';'.join(r.get('semantic_tags') or [])
            w.writerow(row)

    rights_csv = rdir / 'MEME_PACK_RIGHTS_REVIEW.csv'
    r_fields = [
        'id', 'rel_path', 'display_name', 'source_url', 'csv_license_claim',
        'rights_status', 'rights_reason', 'music_like', 'content_flags',
        'allowed_usage', 'promoted_to_production', 'human_listening_review', 'sha256',
    ]
    with rights_csv.open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=r_fields)
        w.writeheader()
        for r in records:
            row = {k: r.get(k, '') for k in r_fields}
            row['content_flags'] = ';'.join(r.get('content_flags') or [])
            w.writerow(row)

    rej_csv = rdir / 'MEME_PACK_REJECTED.csv'
    with rej_csv.open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['id', 'rel_path', 'status', 'sha256', 'expected_sha256', 'reason'])
        w.writeheader()
        for r in rejected:
            w.writerow(r)

    prev_html = audio_preview.generate_meme_preview_html(inv_doc, rdir / 'MEME_SFX_PREVIEW.html')
    return {
        'MEME_PACK_IMPORT_REPORT': str(rep_json),
        'MEME_PACK_INVENTORY': str(inv_csv),
        'MEME_PACK_RIGHTS_REVIEW': str(rights_csv),
        'MEME_PACK_REJECTED': str(rej_csv),
        'MEME_SFX_PREVIEW': str(prev_html),
    }


_TRIVIAL_EVIDENCE_STRINGS = {
    '', 'ok', 'yes', 'true', 'local', 'none', 'n/a', 'na', 'unknown', 'unverified',
    'meme', 'myinstants', 'downloaded', 'found online', 'trust me', 'free', 'fair use',
}


def _validate_rights_evidence_credible(evidence: Dict[str, Any], asset_id: str) -> None:
    if not isinstance(evidence, dict):
        raise PermissionError(f'Cannot promote {asset_id}: rights_evidence dict is required')
    lic = str(evidence.get('license') or '').strip()
    if lic not in PROMOTABLE_LICENSES:
        raise PermissionError(f'Cannot promote {asset_id}: license {lic!r} is not in promotable allowlist {sorted(PROMOTABLE_LICENSES)}')
    ev_src = str(evidence.get('evidence_source') or '').strip()
    if len(ev_src) < 12 or ev_src.lower() in _TRIVIAL_EVIDENCE_STRINGS or len(set(ev_src.lower())) < 5:
        raise PermissionError(
            f'Cannot promote {asset_id}: rights_evidence.evidence_source must provide credible asset-specific proof '
            f'(non-trivial documentation/URL/receipt/origin >= 12 chars, got {ev_src!r})'
        )
    allowed_ctx = evidence.get('allowed_contexts')
    if allowed_ctx is not None:
        if not isinstance(allowed_ctx, list) or not allowed_ctx:
            raise PermissionError(f'Cannot promote {asset_id}: allowed_contexts must be a non-empty list')


def _resolve_meme_record_paths(rec: Dict[str, Any], rt: Path) -> Tuple[Path, Optional[Path]]:
    """Re-derive portable paths against current runtime_root (never blindly trust foreign-host paths)."""
    lp_rel = rec.get('local_rel_path')
    if lp_rel:
        lp = runtime_paths.from_portable_relpath(str(lp_rel), rt)
    else:
        p_raw = Path(str(rec.get('local_path') or ''))
        if p_raw.is_file():
            lp = ensure_within(p_raw, rt / 'user_imports')
        else:
            pack_name = str(rec.get('pack_name') or 'roblox_viral_meme_sounds')
            zsha = str(rec.get('zip_sha256') or '')
            rel = str(rec.get('rel_path') or '')
            cand1 = rt / 'user_imports' / pack_name / zsha / 'roblox_viral_meme_sounds' / rel
            cand2 = rt / 'user_imports' / pack_name / zsha / rel
            lp = ensure_within(cand1 if cand1.is_file() else cand2, rt / 'user_imports')
    pp: Optional[Path] = None
    if rec.get('rel_path_prod'):
        pp = ensure_within(rt / 'sfx_packs' / str(rec['rel_path_prod']), rt / 'sfx_packs')
    elif rec.get('promoted_path'):
        cand_p = Path(str(rec['promoted_path']))
        if cand_p.is_file():
            pp = ensure_within(cand_p, rt / 'sfx_packs')
    return lp, pp


def load_user_meme_inventory(runtime_root_override: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    rt = runtime_root(runtime_root_override)
    p = rt / 'audio_index' / 'user_meme_inventory.json'
    if not p.is_file():
        return None
    try:
        inv = json.loads(p.read_text(encoding='utf8'))
        for r in inv.get('records') or []:
            try:
                lp, pp = _resolve_meme_record_paths(r, rt)
                r['local_path'] = str(lp)
                if pp is not None:
                    r['promoted_path'] = str(pp)
            except Exception:
                pass
        return inv
    except Exception:
        return None


def audit_user_meme_pack(
    pack_id: Optional[str] = None,
    runtime_root_override: Optional[Path] = None,
    report_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Re-verify every record in stored private user_meme_inventory.json (rehash + strict decode + rights)."""
    rt = runtime_root(runtime_root_override)
    inv = load_user_meme_inventory(rt)
    if not inv:
        raise FileNotFoundError(f'User meme inventory not found under {rt / "audio_index" / "user_meme_inventory.json"}')

    updated = []
    rejected = []
    for r in inv.get('records') or []:
        rec = dict(r)
        lp, pp = _resolve_meme_record_paths(rec, rt)
        ensure_within(lp, rt / 'user_imports')
        rec['local_path'] = str(lp)
        if lp.is_file():
            rec['local_rel_path'] = runtime_paths.to_portable_relpath(lp, rt)
        actual_sha = _sha256_file(lp) if lp.is_file() else ''
        rec['hash_match'] = bool(actual_sha and actual_sha == rec.get('expected_sha256'))
        rec['hash_mismatch'] = not rec['hash_match']
        dec = strict_probe_and_decode(lp) if lp.is_file() else {'decode_ok': False, 'reason': 'missing_file'}
        rec['decode_ok'] = bool(dec.get('decode_ok'))
        rec['decode_error'] = dec.get('reason', '')
        # Also verify promoted target integrity if marked promoted
        if rec.get('promoted_to_production'):
            if pp is None or not pp.is_file() or _sha256_file(pp) != actual_sha:
                rec['promoted_to_production'] = False
                rec['rights_reason'] = 'Promoted target missing or tampered hash mismatch'
        ok_r, st_r, reasons_r = verify_meme_rights(rec)
        rec['status'] = st_r
        if not ok_r:
            rec['promoted_to_production'] = False
            if reasons_r and not rec.get('decode_ok'):
                rejected.append({
                    'id': rec['id'], 'rel_path': rec['rel_path'], 'status': st_r,
                    'sha256': actual_sha, 'expected_sha256': rec.get('expected_sha256', ''),
                    'reason': rec['decode_error'] or '; '.join(reasons_r),
                })
        updated.append(rec)

    inv['records'] = updated
    inv['rejected'] = rejected
    inv['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    if inv.get('summary'):
        inv['summary']['strict_decode_valid_count'] = sum(1 for r in updated if r['decode_ok'])
        inv['summary']['strict_decode_failed_count'] = sum(1 for r in updated if not r['decode_ok'])
        inv['summary']['promoted_production_count'] = sum(1 for r in updated if r['promoted_to_production'])
    _write_atomic_json(rt / 'audio_index' / 'user_meme_inventory.json', inv)
    if report_dir is not None:
        export_meme_pack_reports(inv, Path(report_dir))
    return inv


def promote_meme_asset(
    asset_id: str,
    rights_evidence: Dict[str, Any],
    runtime_root_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """Promote ONE verified, rights-cleared user meme asset to shared production `sfx_packs/user_roblox_viral_memes/`.

    Fail-closed: rejects missing/unverified/NC licenses, trivial/non-credible evidence, corrupt decode, or hash mismatch.
    Never modifies the original archive or original private intake copy.
    """
    rt = runtime_root(runtime_root_override)
    index_p = rt / 'audio_index' / 'user_meme_inventory.json'
    if not index_p.is_file():
        raise FileNotFoundError(f'No user meme inventory found at {index_p}')
    _validate_rights_evidence_credible(rights_evidence, asset_id)
    lic = str(rights_evidence['license']).strip()

    with runtime_lock(rt / 'locks' / 'user_meme_promote.lock'):
        inv = json.loads(index_p.read_text(encoding='utf8'))
        target = next((r for r in inv.get('records', []) if r['id'] == asset_id), None)
        if target is None:
            raise KeyError(f'Unknown user meme asset_id: {asset_id}')
        lp, _ = _resolve_meme_record_paths(target, rt)
        ensure_within(lp, rt / 'user_imports')
        actual_sha = _sha256_file(lp)
        if actual_sha != target.get('sha256'):
            raise RuntimeError(f'Hash mismatch on {asset_id}: expected {target.get("sha256")}, got {actual_sha}')
        dec = strict_probe_and_decode(lp)
        if not dec.get('decode_ok'):
            raise RuntimeError(f'Cannot promote corrupt/undecodable asset {asset_id}: {dec.get("reason")}')

        prod_dir = rt / 'sfx_packs' / 'user_roblox_viral_memes'
        prod_dir.mkdir(parents=True, exist_ok=True)
        ext = lp.suffix.lower() or '.mp3'
        prod_file = ensure_within(prod_dir / f'{asset_id}_{actual_sha[:12]}{ext}', prod_dir)
        if not prod_file.is_file():
            # Hardlink when same filesystem to avoid duplicate storage, fallback atomic copy
            try:
                os.link(lp, prod_file)
            except OSError:
                tmp = prod_file.with_suffix('.tmp')
                shutil.copy2(lp, tmp)
                runtime_paths.atomic_replace(tmp, prod_file)

        target['rights_status'] = 'RIGHTS_CLEARED'
        target['verified_license'] = lic
        target['rights_reason'] = f'Cleared via {rights_evidence["evidence_source"]}'
        target['rights_evidence'] = {
            'license': lic,
            'evidence_source': str(rights_evidence['evidence_source']),
            'allowed_contexts': list(rights_evidence.get('allowed_contexts') or ['monetized_ugc']),
            'attribution': str(rights_evidence.get('attribution') or ''),
            'authorized_by': str(rights_evidence.get('authorized_by') or 'explicit_local_operator'),
            'source_sha256': actual_sha,
            'verified_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        }
        target['promoted_to_production'] = True
        target['local_rel_path'] = runtime_paths.to_portable_relpath(lp, rt)
        target['promoted_path'] = str(prod_file)
        target['rel_path_prod'] = f'user_roblox_viral_memes/{prod_file.name}'
        target['allowed_usage'] = 'production_monetized_ugc'
        target['status'] = 'READY_LOCAL_VERIFIED'

        if inv.get('summary'):
            inv['summary']['rights_cleared_count'] = sum(1 for r in inv['records'] if r['rights_status'] == 'RIGHTS_CLEARED')
            inv['summary']['promoted_production_count'] = sum(1 for r in inv['records'] if r['promoted_to_production'])
            inv['summary']['meme_production_availability_gate'] = 'PASS' if inv['summary']['promoted_production_count'] > 0 else 'BLOCKED_RIGHTS_UNVERIFIED'
        inv['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        _write_atomic_json(index_p, inv)
        return dict(target)


def select_meme_sfx(
    event: str,
    mood: str = '',
    dialogue_regions: Optional[List[Tuple[float, float]]] = None,
    inventory: Optional[Dict[str, Any]] = None,
    policy: Optional[Dict[str, Any]] = None,
    seed: int = 0,
    onset_s: float = 0.0,
    exclude_music_like: bool = False,
) -> Dict[str, Any]:
    """Select an eligible, rights-cleared & promoted meme SFX for a scene event.

    NEVER selects unverified/audition-only/corrupt assets. Returns structured decision dict
    including `selected`, `requested_id`, `status`, `reason`, and `score`.
    """
    pol = policy or {}
    mode = str(pol.get('meme_policy') or pol.get('mode') or 'auto').lower()
    explicit_id = pol.get('explicit_sfx_id')
    excluded = set(pol.get('excluded_sfx_ids') or [])
    usage_ctx = str(pol.get('usage_context') or 'monetized_ugc')
    story_genre = str(pol.get('genre') or mood or '').lower()

    if mode == 'off':
        return {'selected': None, 'requested_id': explicit_id, 'status': 'SKIPPED_POLICY_OFF', 'reason': 'meme_policy=off'}

    inv = inventory if inventory is not None else load_user_meme_inventory(pol.get('runtime_root'))
    records = (inv or {}).get('records') or []

    # Explicit user-locked meme ID: fail closed if missing/excluded/blocked — never silently substitute!
    if explicit_id and str(explicit_id).startswith('USER-MEME-'):
        if explicit_id in excluded:
            return {'selected': None, 'requested_id': explicit_id, 'status': 'BLOCKED_EXCLUDED', 'reason': f'Explicit meme {explicit_id} is in excluded_sfx_ids'}
        rec = next((r for r in records if r['id'] == explicit_id), None)
        if rec is None:
            return {'selected': None, 'requested_id': explicit_id, 'status': 'BLOCKED_MISSING', 'reason': f'Explicit meme {explicit_id} not in inventory'}
        ok, st, reasons = verify_meme_rights(rec, usage_context=usage_ctx)
        if not ok or not rec.get('promoted_to_production'):
            return {'selected': None, 'requested_id': explicit_id, 'status': f'BLOCKED_{st}', 'reason': '; '.join(reasons) or 'Not promoted'}
        if exclude_music_like and rec.get('music_like'):
            return {'selected': None, 'requested_id': explicit_id, 'status': 'BLOCKED_MUSIC_FREE', 'reason': 'Music-like meme clip excluded in music-free mode'}
        return {'selected': rec, 'requested_id': explicit_id, 'status': 'SELECTED_EXPLICIT', 'reason': 'Explicit rights-cleared promoted asset', 'score': 100.0}

    # Check dialogue overlap guard (avoid voice-reaction memes over active speech)
    in_speech = any((a - 0.05) <= onset_s <= (b + 0.05) for a, b in (dialogue_regions or []))
    dramatic_or_youth = any(k in story_genre for k in ('drama', 'emotional', 'sad', 'noah', 'young', 'heart', 'warm', 'relief'))
    q_toks = set(re.findall(r'[a-z0-9]+', f'{event} {mood}'.lower()))

    scored = []
    for rec in records:
        if rec['id'] in excluded:
            continue
        if not rec.get('promoted_to_production'):
            continue
        ok, st, _ = verify_meme_rights(rec, usage_context=usage_ctx)
        if not ok:
            continue
        if exclude_music_like and rec.get('music_like'):
            continue
        cflags = set(rec.get('content_flags') or [])
        if dramatic_or_youth and (cflags & {'violence_gunshot', 'violence_body_horror', 'crude_humor', 'profanity_review', 'distress_scream'}):
            continue
        if in_speech and (rec.get('pack_category') == 'voice_reactions' or 'extended_speech' in cflags):
            continue
        if float(rec.get('actual_duration_s') or 99.0) > 4.5 and in_speech:
            continue
        tags = set(str(t).lower() for t in (rec.get('semantic_tags') or []))
        overlap = len(q_toks & tags)
        if overlap == 0:
            continue
        score = overlap * 5.0 + (2.0 if float(rec.get('actual_duration_s') or 9.0) <= 2.2 else 0.0)
        tie = int(hashlib.sha256(f'{seed}:{rec["id"]}'.encode('utf8')).hexdigest()[:8], 16)
        scored.append((-score, tie, rec))

    if not scored:
        return {
            'selected': None,
            'requested_id': explicit_id,
            'status': 'NO_ELIGIBLE_PROMOTED_MEME',
            'reason': '0 rights-cleared promoted meme assets matched event/context constraints',
            'score': 0.0,
        }
    scored.sort(key=lambda x: (x[0], x[1]))
    best = scored[0][2]
    return {
        'selected': best,
        'requested_id': explicit_id,
        'status': 'SELECTED_AUTO',
        'reason': f'Matched promoted meme {best["id"]} (score={-scored[0][0]:.1f})',
        'score': round(-scored[0][0], 2),
    }
