#!/usr/bin/env python3
"""R2.A4.R1 Mandatory Tests — Music Source Rights, Fault Injection, SFX Integrity & Offline Audition."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / 'scripts'
for p in (str(SCRIPTS), str(REPO_ROOT / 'kit')):
    if p not in sys.path:
        sys.path.insert(0, p)

import audio_preview
import beat_analyzer
import music_registry
import sfx_registry


FFMPEG = shutil.which('ffmpeg') or 'ffmpeg'


def _make_valid_mp3(path: Path, freq_hz: float = 220.0, dur_s: float = 2.0, sr: int = 48000):
    wav_tmp = path.with_suffix('.tmp.wav')
    t = np.arange(int(sr * dur_s)) / float(sr)
    beat = (np.sin(2 * np.pi * 2.0 * t) > 0.7).astype(np.float64)
    sig = 0.25 * np.sin(2 * np.pi * freq_hz * t) * (0.4 + 0.6 * beat)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    wavfile.write(str(wav_tmp), sr, np.stack([pcm, pcm], axis=1))
    subprocess.run(
        [FFMPEG, '-v', 'error', '-y', '-i', str(wav_tmp), '-c:a', 'libmp3lame', '-b:a', '128k', str(path)],
        check=True,
    )
    wav_tmp.unlink(missing_ok=True)


class TestR2A4R1AudioLibrary(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='test_audio_lib_'))
        self.rt = self.tmp / 'runtime'
        self.rt.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_music_catalog_preserves_legacy_ids_and_composition_uniqueness(self):
        cat = music_registry.load_music_catalog()
        tracks = cat['tracks']
        ids = {t['track_id'] for t in tracks}
        for legacy_id in ('NCS-PHONK-01', 'NCS-PHONK-02', 'NCS-PHONK-03', 'NCS-PHONK-04',
                          'NCS-PHONK-05', 'NCS-PHONK-06', 'NCS-PHONK-07',
                          'PROC-PHONK-MELODIC', 'PROC-MYSTERY-RAIN', 'PROC-WARM-PAYOFF'):
            self.assertIn(legacy_id, ids)
        ext = [t for t in tracks if t.get('origin') != 'ORIGINAL_PROCEDURAL']
        comp_ids = {t.get('composition_id') or t['track_id'] for t in ext}
        self.assertGreaterEqual(len(comp_ids), 50)
        self.assertEqual(len(comp_ids), len(ext), 'Variants must not inflate external catalog count')

    def test_music_rights_validator_rejects_disallowed_contexts_and_hosts(self):
        good = music_registry.get_track('NCS-PHONK-01')
        ok, status, _, reasons = music_registry.verify_track_rights(good, usage_context='monetized_ugc', platform='YouTube')
        self.assertTrue(ok, reasons)

        # Paid ads without commercial license must be blocked
        ok_ad, _, _, r_ad = music_registry.verify_track_rights(good, usage_context='paid_ads', platform='YouTube')
        self.assertFalse(ok_ad)
        self.assertTrue(any('commercial' in r.lower() or 'paid' in r.lower() for r in r_ad), r_ad)

        # CC-BY-NC rejected for monetized UGC
        bad_nc = dict(good, license_name='CC-BY-NC-4.0', rights=dict(good['rights'], monetization_ugc=False))
        ok_nc, _, _, _ = music_registry.verify_track_rights(bad_nc, usage_context='monetized_ugc', platform='YouTube')
        self.assertFalse(ok_nc)

        # Unauthorized download host rejected
        bad_host = dict(good, download_url='https://evil.example.com/rip.mp3')
        ok_h, _, _, r_h = music_registry.verify_track_rights(bad_host, usage_context='monetized_ugc', platform='YouTube')
        self.assertFalse(ok_h)
        self.assertTrue(any('host' in r.lower() or 'url' in r.lower() or 'allow' in r.lower() for r in r_h), r_h)

        # Missing attribution rejected when required
        bad_attr = dict(good, attribution='')
        ok_a, _, _, _ = music_registry.verify_track_rights(bad_attr, usage_context='monetized_ugc', platform='YouTube')
        self.assertFalse(ok_a)

    def test_transport_fault_injection_quarantine_and_warm_cache_zero_downloads(self):
        good_mp3 = self.tmp / 'valid_source.mp3'
        _make_valid_mp3(good_mp3, freq_hz=261.6, dur_s=2.0)
        good_bytes = good_mp3.read_bytes()
        sha8 = hashlib.sha256(good_bytes).hexdigest()[:8]

        track = {
            'track_id': 'NCS-TEST-01',
            'slug': 'testtrack',
            'version_id': 'instrumental',
            'title': 'Test Track (Instrumental)',
            'artist': 'Test Artist',
            'origin': 'ncs_official',
            'category': 'melodic_phonk',
            'instrumental': True,
            'official_page_url': 'https://ncs.io/testtrack',
            'download_url': f'https://audio.ncs.io/testtrack/instrumental-{sha8}.mp3',
            'license_name': 'NCS Usage Policy',
            'license_url': 'https://ncs.io/usage-policy',
            'attribution': 'Song: Test Artist - Test Track [NCS Release]',
            'rights': {
                'use_in_ugc_video': True,
                'monetization_ugc': True,
                'platforms': ['YouTube', 'TikTok'],
                'redistribution_in_skill': False,
                'attribution_required_longform': True,
                'paid_ads_commercial_license_needed': True,
            },
        }
        cat = {'schema_version': '2.0', 'tracks': [track]}
        pol = {'allow_network': True, 'usage_context': 'monetized_ugc', 'platform': 'youtube'}
        target_p = music_registry.local_track_path(track, self.rt)

        # Fault 1: HTTP 404
        def _t_404(url, dest, max_bytes=10**7, timeout=5.0):
            return 404, {'content-type': 'text/html'}, 0
        r404 = music_registry.acquire_track('NCS-TEST-01', policy=pol, runtime_root_override=self.rt, catalog=cat, transport=_t_404)
        self.assertNotEqual(r404['status'], 'READY_LOCAL_VERIFIED')
        self.assertFalse(target_p.exists())

        # Fault 2: HTML masquerading as audio
        def _t_html(url, dest, max_bytes=10**7, timeout=5.0):
            data = b'<html><body>Login required</body></html>'
            dest.write_bytes(data)
            return 200, {'content-type': 'text/html'}, len(data)
        rhtml = music_registry.acquire_track('NCS-TEST-01', policy=pol, runtime_root_override=self.rt, catalog=cat, transport=_t_html)
        self.assertNotEqual(rhtml['status'], 'READY_LOCAL_VERIFIED')
        self.assertFalse(target_p.exists())

        # Fault 3: Corrupt truncated MP3 -> quarantined, not promoted
        def _t_corrupt(url, dest, max_bytes=10**7, timeout=5.0):
            data = b'ID3\x03\x00\x00\x00\x00\x00\x00BROKEN_AUDIO_PAYLOAD'
            dest.write_bytes(data)
            return 200, {'content-type': 'audio/mpeg'}, len(data)
        rcor = music_registry.acquire_track('NCS-TEST-01', policy=pol, runtime_root_override=self.rt, catalog=cat, transport=_t_corrupt)
        self.assertNotEqual(rcor['status'], 'READY_LOCAL_VERIFIED')
        self.assertFalse(target_p.exists())

        # Fault 4: Network exception / timeout
        def _t_err(url, dest, max_bytes=10**7, timeout=5.0):
            raise ConnectionError('simulated network drop')
        rerr = music_registry.acquire_track('NCS-TEST-01', policy=pol, runtime_root_override=self.rt, catalog=cat, transport=_t_err)
        self.assertNotEqual(rerr['status'], 'READY_LOCAL_VERIFIED')
        self.assertFalse(target_p.exists())

        # Success: valid bytes -> cached + verified
        calls = {'n': 0}
        def _t_ok(url, dest, max_bytes=10**7, timeout=5.0):
            calls['n'] += 1
            dest.write_bytes(good_bytes)
            return 200, {'content-type': 'audio/mpeg'}, len(good_bytes)

        rok = music_registry.acquire_track('NCS-TEST-01', policy=pol, runtime_root_override=self.rt, catalog=cat, transport=_t_ok)
        self.assertEqual(rok['status'], 'READY_LOCAL_VERIFIED', rok)
        self.assertTrue(target_p.is_file())
        self.assertEqual(calls['n'], 1)

        # Warm cache hit -> ZERO transport calls!
        rwarm = music_registry.acquire_track('NCS-TEST-01', policy=pol, runtime_root_override=self.rt, catalog=cat, transport=_t_ok)
        self.assertEqual(rwarm['status'], 'READY_LOCAL_VERIFIED')
        self.assertEqual(calls['n'], 1, 'Warm cache must not redownload')

        # Beatmap cache + tamper detection
        bm1, _, _ = beat_analyzer.get_or_analyze_beatmap(target_p, self.rt / 'beatmaps')
        ok_g, _ = beat_analyzer.validate_beat_grid(bm1)
        self.assertTrue(ok_g)
        tampered = bytearray(target_p.read_bytes())
        tampered[-10] ^= 0xFF
        target_p.write_bytes(bytes(tampered))
        v_tamp = music_registry.validate_local_track(target_p, expected_hash=rok.get('local_sha256') or rok.get('sha256'), expected_metadata=track)
        self.assertFalse(v_tamp['valid'])

    def test_sfx_strict_release_rejects_traversal_and_hash_bypass(self):
        wav_p = self.rt / 'sfx_packs' / 'demo' / 'pop.wav'
        wav_p.parent.mkdir(parents=True, exist_ok=True)
        sr = 48000
        t = np.arange(int(0.08 * sr)) / float(sr)
        sig = (0.4 * np.sin(2 * np.pi * 800 * t) * np.exp(-25 * t) * 32767.0).astype(np.int16)
        wavfile.write(str(wav_p), sr, sig)
        good_sha = sfx_registry.sha256_file(wav_p)

        entry = {
            'id': 'TEST-POP-01',
            'source_kind': 'external',
            'rel_path': 'demo/pop.wav',
            'sha256': good_sha,
            'license': 'CC0-1.0',
        }
        old_skip = os.environ.get('BLOX_SKIP_SFX_HASH')
        os.environ['BLOX_SKIP_SFX_HASH'] = '1'
        try:
            a = sfx_registry.resolve_asset_audio(entry, packs_root=self.rt / 'sfx_packs', strict_release=True)
            self.assertGreater(len(a), 100)

            # Tampered hash MUST FAIL in strict_release even with BLOX_SKIP_SFX_HASH=1
            bad_entry = dict(entry, sha256='f' * 64)
            with self.assertRaises((ValueError, RuntimeError)):
                sfx_registry.resolve_asset_audio(bad_entry, packs_root=self.rt / 'sfx_packs', strict_release=True)

            # Traversal path MUST FAIL
            trav_entry = dict(entry, rel_path='../../etc/passwd')
            with self.assertRaises((PermissionError, ValueError, RuntimeError, FileNotFoundError)):
                sfx_registry.resolve_asset_audio(trav_entry, packs_root=self.rt / 'sfx_packs', strict_release=True)
        finally:
            if old_skip is None:
                os.environ.pop('BLOX_SKIP_SFX_HASH', None)
            else:
                os.environ['BLOX_SKIP_SFX_HASH'] = old_skip

        sil_p = self.tmp / 'silence.wav'
        wavfile.write(str(sil_p), sr, np.zeros(sr // 2, dtype=np.int16))
        ok_sil, meta_sil = sfx_registry.validate_asset(str(sil_p))
        self.assertFalse(ok_sil, meta_sil)

        quiet_p = self.tmp / 'quiet.wav'
        q = (0.015 * np.sin(2 * np.pi * 440 * np.arange(sr // 4) / sr) * 32767.0).astype(np.int16)
        wavfile.write(str(quiet_p), sr, q)
        ok_q, meta_q = sfx_registry.validate_asset(str(quiet_p))
        self.assertTrue(ok_q, meta_q)

    def test_offline_preview_html_escaping_and_zero_cdn(self):
        fake_wav = self.tmp / 'safe.wav'
        wavfile.write(str(fake_wav), 48000, np.ones(4800, dtype=np.int16) * 5000)
        xss_title = 'Track </script><script>alert("xss")</script>'
        out_m = self.tmp / 'MUSIC_PREVIEW.html'
        audio_preview.generate_music_preview_html(
            {
                'summary': {'distinct_external_ready_compositions': 1},
                'records': [
                    {
                        'track_id': 'T-1',
                        'title': xss_title,
                        'artist': '<b>Artist</b>',
                        'category': 'melodic_phonk',
                        'status': 'READY_LOCAL_VERIFIED',
                        'local_playable': True,
                        'local_path': str(fake_wav),
                        'detected_bpm': 128.0,
                        'duration_s': 10.0,
                        'instrumental': True,
                    },
                    {
                        'track_id': 'T-BAD',
                        'title': 'Corrupt Track',
                        'artist': 'Bad',
                        'category': 'dark_phonk',
                        'status': 'CORRUPT',
                        'local_playable': False,
                        'local_path': '',
                        'reason': 'DECODE_FAILED',
                    },
                ],
            },
            out_m,
        )
        html = out_m.read_text(encoding='utf8')
        self.assertNotIn('</script><script>alert', html)
        self.assertNotIn('cdn.', html.lower())
        self.assertIn('T-BAD', html)


if __name__ == '__main__':
    unittest.main()
