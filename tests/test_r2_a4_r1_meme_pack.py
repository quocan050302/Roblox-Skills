#!/usr/bin/env python3
"""R2.A4.R1 Mandatory Tests — User-Supplied Viral Meme SFX Pack Safety, Rights & Gating."""
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / 'scripts'
for p in (str(SCRIPTS), str(REPO_ROOT / 'kit')):
    if p not in sys.path:
        sys.path.insert(0, p)

import sfx_meme_pack
import sound_director


FFMPEG = shutil.which('ffmpeg') or 'ffmpeg'


def _make_mp3(path: Path, freq_hz: float = 520.0, dur_s: float = 0.65, amp: float = 0.35, sr: int = 48000):
    wav_tmp = path.with_suffix('.tmp.wav')
    t = np.arange(int(sr * dur_s)) / float(sr)
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t) * np.exp(-2.5 * t)).astype(np.float32)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    wavfile.write(str(wav_tmp), sr, np.stack([pcm, pcm], axis=1))
    subprocess.run(
        [FFMPEG, '-v', 'error', '-y', '-i', str(wav_tmp), '-c:a', 'libmp3lame', '-b:a', '128k', str(path)],
        check=True,
    )
    wav_tmp.unlink(missing_ok=True)


def _make_silent_mp3(path: Path, dur_s: float = 0.5, sr: int = 48000):
    wav_tmp = path.with_suffix('.tmp.wav')
    pcm = np.zeros((int(sr * dur_s), 2), dtype=np.int16)
    wavfile.write(str(wav_tmp), sr, pcm)
    subprocess.run(
        [FFMPEG, '-v', 'error', '-y', '-i', str(wav_tmp), '-c:a', 'libmp3lame', '-b:a', '128k', str(path)],
        check=True,
    )
    wav_tmp.unlink(missing_ok=True)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _build_synthetic_meme_zip(
    zip_path: Path,
    entries: list,
    bad_csv: bool = False,
    tamper_sha_index: int = -1,
    extra_member: tuple = None,
):
    """Build a synthetic user meme ZIP matching the real SOURCES.csv schema."""
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        if bad_csv:
            zf.writestr('SOURCES.csv', 'broken,csv\n"unclosed')
        else:
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(['file', 'ten_am_thanh', 'url_nguon', 'thoi_luong_giay', 'nhom', 'ngay_tai', 'muc_tim_thay', 'giay_phep', 'sha256'])
            for idx, e in enumerate(entries, start=1):
                sha = '0' * 64 if idx == tamper_sha_index else e['sha256']
                w.writerow([
                    e['rel'],
                    e['title'],
                    e.get('source_url', 'https://example.invalid/meme'),
                    str(e.get('dur_s', 0.6)),
                    e['category'],
                    '2026-11-29',
                    e.get('tags', 'meme'),
                    e.get('license', 'Unverified / user uploaded'),
                    sha,
                ])
            zf.writestr('SOURCES.csv', buf.getvalue())
            zf.writestr('README.txt', 'Synthetic test meme pack\n')
        for e in entries:
            zf.writestr(e['rel'], e['data'])
        if extra_member is not None:
            zf.writestr(extra_member[0], extra_member[1])


class TestR2A4R1MemePack(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='test_meme_pack_'))
        self.rt = self.tmp / 'runtime'
        self.rt.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_zip_safety_rejects_traversal_symlink_oversize_duplicate(self):
        # 1. Path traversal
        z_trav = self.tmp / 'trav.zip'
        with zipfile.ZipFile(z_trav, 'w') as zf:
            zf.writestr('../escape.mp3', b'ID3xxxx')
        with self.assertRaises(ValueError):
            sfx_meme_pack.inspect_zip_safety(z_trav)

        # 2. Unix symlink entry inside ZIP
        z_sym = self.tmp / 'sym.zip'
        with zipfile.ZipFile(z_sym, 'w') as zf:
            zi = zipfile.ZipInfo('voice_reactions/link.mp3')
            zi.create_system = 3
            zi.external_attr = (0o120777 << 16)
            zf.writestr(zi, '/etc/passwd')
        with self.assertRaises(ValueError):
            sfx_meme_pack.inspect_zip_safety(z_sym)

        # 3. Oversized expansion cap
        z_big = self.tmp / 'big.zip'
        with zipfile.ZipFile(z_big, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr('a.mp3', b'\x00' * 100000)
        with self.assertRaises(ValueError):
            sfx_meme_pack.inspect_zip_safety(z_big, max_expanded_bytes=4096)

        # 4. Duplicate member paths
        z_dup = self.tmp / 'dup.zip'
        with zipfile.ZipFile(z_dup, 'w') as zf:
            zf.writestr('impacts_reveals/a.mp3', b'1234')
            zf.writestr('impacts_reveals/a.mp3', b'5678')
        with self.assertRaises(ValueError):
            sfx_meme_pack.inspect_zip_safety(z_dup)

    def test_import_detects_tampered_sha_truncated_mp3_silence_and_bad_csv(self):
        good_p = self.tmp / 'good.mp3'
        sil_p = self.tmp / 'sil.mp3'
        _make_mp3(good_p, freq_hz=440.0, dur_s=0.55)
        _make_silent_mp3(sil_p, dur_s=0.50)

        # Corrupt CSV rejected
        z_badcsv = self.tmp / 'badcsv.zip'
        _build_synthetic_meme_zip(z_badcsv, [], bad_csv=True)
        with self.assertRaises(ValueError):
            sfx_meme_pack.import_user_meme_pack(str(z_badcsv), runtime_root_override=self.rt)

        bad_mp3_bytes = b'ID3\x03\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x00BROKEN'
        entries = [
            {'category': 'impacts_reveals', 'rel': 'impacts_reveals/001_pop.mp3', 'title': 'Pop Accent', 'data': good_p.read_bytes(), 'sha256': _sha256_bytes(good_p.read_bytes())},
            {'category': 'voice_reactions', 'rel': 'voice_reactions/002_bad.mp3', 'title': 'Truncated Clip', 'data': bad_mp3_bytes, 'sha256': _sha256_bytes(bad_mp3_bytes)},
            {'category': 'screams_laughs', 'rel': 'screams_laughs/003_silent.mp3', 'title': 'Silent Clip', 'data': sil_p.read_bytes(), 'sha256': _sha256_bytes(sil_p.read_bytes())},
        ]
        zp = self.tmp / 'mixed_faults.zip'
        _build_synthetic_meme_zip(zp, entries, tamper_sha_index=1)

        inv = sfx_meme_pack.import_user_meme_pack(str(zp), runtime_root_override=self.rt)
        self.assertEqual(inv['summary']['imported_records'], 3)
        by_rel = {r['rel_path']: r for r in inv['records']}
        # Record 1: tampered manifest SHA detected
        self.assertFalse(by_rel['impacts_reveals/001_pop.mp3']['hash_match'])
        # Record 2: broken MP3 fails strict -xerror decode
        self.assertFalse(by_rel['voice_reactions/002_bad.mp3']['decode_ok'])
        # Record 3: pure silence fails decode_ok (SILENT_AUDIO)
        self.assertFalse(by_rel['screams_laughs/003_silent.mp3']['decode_ok'])
        # None promoted to production
        self.assertEqual(inv['summary']['promoted_production_count'], 0)
        self.assertEqual(inv['summary']['rights_cleared_count'], 0)

    def test_idempotent_reimport_preserves_stable_id_and_storage(self):
        p1 = self.tmp / 'tone1.mp3'
        _make_mp3(p1, freq_hz=587.0, dur_s=0.5)
        b1 = p1.read_bytes()
        entries = [
            {'category': 'impacts_reveals', 'rel': 'impacts_reveals/001_whoosh_test.mp3', 'title': 'Test Pop', 'data': b1, 'sha256': _sha256_bytes(b1)},
        ]
        zp = self.tmp / 'idem.zip'
        _build_synthetic_meme_zip(zp, entries)

        inv1 = sfx_meme_pack.import_user_meme_pack(str(zp), runtime_root_override=self.rt)
        files_before = sorted(str(p) for p in (self.rt / 'user_imports').rglob('*') if p.is_file())
        inv2 = sfx_meme_pack.import_user_meme_pack(str(zp), runtime_root_override=self.rt)
        files_after = sorted(str(p) for p in (self.rt / 'user_imports').rglob('*') if p.is_file())
        self.assertEqual(inv1['records'][0]['id'], inv2['records'][0]['id'])
        self.assertEqual(inv1['records'][0]['sha256'], inv2['records'][0]['sha256'])
        self.assertEqual(files_before, files_after)

    def test_unverified_blocked_and_promoted_fixture_mixed_with_delta_and_music_free_exclusion(self):
        p_fx = self.tmp / 'synth_comedy_boing.mp3'
        p_mus = self.tmp / 'synth_meme_jingle.mp3'
        _make_mp3(p_fx, freq_hz=660.0, dur_s=0.45, amp=0.55)
        _make_mp3(p_mus, freq_hz=330.0, dur_s=1.20, amp=0.50)
        entries = [
            {
                'category': 'screams_laughs',
                'rel': 'screams_laughs/001_original_comedy_boing.mp3',
                'title': 'Original Comedy Boing',
                'data': p_fx.read_bytes(),
                'sha256': _sha256_bytes(p_fx.read_bytes()),
                'tags': 'comedy,reaction,boing,surprise',
            },
            {
                'category': 'fails_transitions',
                'rel': 'fails_transitions/002_original_jingle_theme.mp3',
                'title': 'Original Dramatic Jingle Music Theme Song',
                'data': p_mus.read_bytes(),
                'sha256': _sha256_bytes(p_mus.read_bytes()),
                'tags': 'music,theme,song,dramatic',
            },
        ]
        zp = self.tmp / 'comedy_pack.zip'
        _build_synthetic_meme_zip(zp, entries)

        inv = sfx_meme_pack.import_user_meme_pack(str(zp), runtime_root_override=self.rt)
        fx_id = inv['records'][0]['id']
        mus_id = inv['records'][1]['id']

        # BEFORE promotion: unverified asset MUST NOT be selected
        cands_before = sfx_meme_pack.select_meme_sfx(
            'comedy surprise reaction',
            mood='comedy',
            policy={'mode': 'auto', 'runtime_root': self.rt},
        )
        self.assertIsNone(cands_before.get('selected'))

        proj = self.tmp / 'proj_comedy'
        proj.mkdir(parents=True, exist_ok=True)
        sr = 48000
        t = np.arange(sr * 3) / float(sr)
        vo = (0.20 * np.sin(2 * np.pi * 210 * t)).astype(np.float32)
        wavfile.write(str(proj / 'vo.wav'), sr, (vo * 32767.0).astype(np.int16))
        spec = {
            'dur': 3.0,
            'shots': [
                {'t0': 0.0, 't1': 1.5, 'text': 'Wait what happened?', 'mood': 'comedy', 'cam': 'mcu'},
                {'t0': 1.5, 't1': 3.0, 'text': 'No way!', 'mood': 'comedy', 'cam': 'cu'},
            ],
            'music_policy': {'mode': 'none'},
            'meme_policy': {'mode': 'auto', 'max_per_video': 2},
            'audio_cues': [{'t': 1.6, 'asset_id': fx_id, 'gain_db': -4.0}],
            'export_music_free': True,
        }

        old_rt = os.environ.get('BLOX_RUNTIME_ROOT')
        os.environ['BLOX_RUNTIME_ROOT'] = str(self.rt)
        try:
            # 1a. Explicitly requesting an unverified USER-MEME-* MUST fail closed (PermissionError)!
            with self.assertRaises(PermissionError):
                sound_director.prepare_audio_plan(str(proj), spec, runtime_root_override=self.rt)

            # 1b. Auto mode with unverified pack produces 0 memes mixed
            spec_auto = dict(spec, audio_cues=[])
            plan_blocked = sound_director.prepare_audio_plan(str(proj), spec_auto, runtime_root_override=self.rt)
            stems_no_meme = proj / 'stems_no_meme'
            res_no_meme = sound_director.render_stems(
                str(proj), spec_auto, out_dir=str(stems_no_meme), audio_plan=plan_blocked, runtime_root_override=self.rt,
            )
            self.assertEqual(res_no_meme['provenance'].get('meme_used_count', 0), 0)
            _, sfx_before_arr = wavfile.read(str(stems_no_meme / 'SFX_STEM.wav'))
            rms_before = float(np.sqrt(np.mean(sfx_before_arr.astype(np.float64) ** 2)))

            # 2. Promote fx_id AND mus_id with valid original/CC0 rights evidence
            ev = {
                'license': 'CC0-1.0',
                'evidence_source': 'Synthetic original fixture generated locally inside unit test',
                'allowed_contexts': ['monetized_ugc'],
                'attribution': 'Original synthetic test tone (CC0-1.0)',
            }
            p_res = sfx_meme_pack.promote_meme_asset(fx_id, ev, runtime_root_override=self.rt)
            self.assertTrue(p_res['promoted_to_production'])
            p_res2 = sfx_meme_pack.promote_meme_asset(mus_id, ev, runtime_root_override=self.rt)
            self.assertTrue(p_res2['promoted_to_production'])

            # 3. Mix with promoted fx_id -> measurable SFX stem energy increase!
            spec_fx = dict(spec)
            spec_fx['audio_cues'] = [{'t': 1.6, 'asset_id': fx_id, 'gain_db': -4.0, 'event': 'comedy_boing'}]
            plan_fx = sound_director.prepare_audio_plan(str(proj), spec_fx, runtime_root_override=self.rt)
            stems_fx = proj / 'stems_with_meme'
            res_fx = sound_director.render_stems(
                str(proj), spec_fx, out_dir=str(stems_fx), audio_plan=plan_fx, runtime_root_override=self.rt,
            )
            self.assertGreaterEqual(res_fx['provenance'].get('meme_used_count', 0), 1, res_fx['provenance'])
            self.assertTrue((stems_fx / 'MEME_SELECTION_REPORT.csv').is_file())
            self.assertTrue((stems_fx / 'MEME_CUE_QA.json').is_file())
            _, sfx_after_arr = wavfile.read(str(stems_fx / 'SFX_STEM.wav'))
            rms_after = float(np.sqrt(np.mean(sfx_after_arr.astype(np.float64) ** 2)))
            self.assertGreater(rms_after, rms_before + 1e-4)

            # 4a. In explicit no-music mode, music-like meme MUST be blocked (BLOCKED_MUSIC_FREE)!
            spec_ml_none = dict(spec)
            spec_ml_none['audio_cues'] = [{'t': 1.2, 'asset_id': mus_id, 'gain_db': -4.0, 'event': 'dramatic_jingle'}]
            with self.assertRaises(PermissionError):
                sound_director.prepare_audio_plan(str(proj), spec_ml_none, runtime_root_override=self.rt)

            # 4b. When music is enabled + export_music_free=True, music-like meme mixes into MIX_MASTER
            #     and is cleanly EXCLUDED from MIX_MUSIC_FREE.wav!
            spec_ml = dict(spec, music_policy={'mode': 'legacy_procedural'})
            spec_ml['audio_cues'] = [{'t': 1.2, 'asset_id': mus_id, 'gain_db': -4.0, 'event': 'dramatic_jingle'}]
            plan_ml = sound_director.prepare_audio_plan(str(proj), spec_ml, runtime_root_override=self.rt)
            stems_ml = proj / 'stems_music_like'
            res_ml = sound_director.render_stems(
                str(proj), spec_ml, out_dir=str(stems_ml), audio_plan=plan_ml, runtime_root_override=self.rt,
            )
            self.assertGreaterEqual(res_ml['provenance'].get('meme_used_count', 0), 1)
            _, mix_m = wavfile.read(str(stems_ml / 'MIX_MASTER.wav'))
            _, mix_mf = wavfile.read(str(stems_ml / 'MIX_MUSIC_FREE.wav'))
            diff = float(np.sqrt(np.mean((mix_m.astype(np.float64) - mix_mf.astype(np.float64)) ** 2)))
            self.assertGreater(diff, 1e-4, 'Music-like meme leaked into MIX_MUSIC_FREE.wav')

            # 5. Simulate missing promoted file after freeze -> fails closed!
            inv_after = sfx_meme_pack.load_user_meme_inventory(self.rt)
            rec_fx = next(r for r in inv_after['records'] if r['id'] == fx_id)
            for p_key in ('promoted_path', 'local_path'):
                if rec_fx.get(p_key) and Path(rec_fx[p_key]).exists():
                    Path(rec_fx[p_key]).unlink()
            with self.assertRaises((RuntimeError, FileNotFoundError, ValueError, PermissionError)):
                sound_director.render_stems(
                    str(proj), spec_fx, out_dir=str(proj / 'stems_missing'), audio_plan=plan_fx, runtime_root_override=self.rt,
                )
        finally:
            if old_rt is None:
                os.environ.pop('BLOX_RUNTIME_ROOT', None)
            else:
                os.environ['BLOX_RUNTIME_ROOT'] = old_rt

    def test_live_submitted_meme_pack_audit_if_present(self):
        inv = sfx_meme_pack.load_user_meme_inventory()
        if not inv:
            self.skipTest('No live user meme inventory imported in default runtime')
        s = inv['summary']
        # Tie frozen baseline expectations specifically to the unpromoted reference archive revision
        # so future authorized promotions or versioned intakes don't falsely fail baseline assertions.
        if s.get('zip_sha256') == sfx_meme_pack.EXPECTED_REFERENCE_ZIP_SHA256:
            self.assertEqual(s['imported_records'], 50)
            self.assertEqual(s['category_counts'], sfx_meme_pack.EXPECTED_CATEGORY_COUNTS)
            rec005 = next((r for r in inv['records'] if '005_rizz' in r.get('rel_path', '')), None)
            self.assertIsNotNone(rec005)
            self.assertFalse(rec005['decode_ok'])
        # Always enforce rights invariant: every promoted record MUST have credible verified evidence!
        for rec in inv.get('records') or []:
            if rec.get('promoted_to_production'):
                ok_r, st_r, reasons = sfx_meme_pack.verify_meme_rights(rec)
                self.assertTrue(ok_r, f'Promoted record {rec.get("id")} failed rights check ({st_r}): {reasons}')
                sfx_meme_pack._validate_rights_evidence_credible(rec.get('rights_evidence') or {}, rec.get('id', ''))
        if s.get('promoted_production_count', 0) == 0:
            self.assertEqual(s['meme_production_availability_gate'], 'BLOCKED_RIGHTS_UNVERIFIED')


if __name__ == '__main__':
    unittest.main()
