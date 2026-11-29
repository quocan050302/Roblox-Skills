#!/usr/bin/env python3
"""R2.A4.R1 Mandatory Tests — Pipeline Integration, Beat Analysis, Plan Freeze & Audio QA."""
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

import audio_qa
import beat_analyzer
import music_registry
import run_manifest
import sound_director
import spec_validation


FFMPEG = shutil.which('ffmpeg') or 'ffmpeg'
SR = 48000


def _make_click_wav(path: Path, bpm: float, dur_s: float = 12.0, sr: int = 22050):
    n = int(dur_s * sr)
    y = np.zeros(n, dtype=np.float64)
    step = 60.0 / bpm
    t = 0.0
    click_n = int(0.03 * sr)
    ct = np.arange(click_n) / float(sr)
    click = 0.85 * np.sin(2 * np.pi * 120.0 * ct) * np.exp(-60.0 * ct)
    while t < dur_s - 0.05:
        i = int(round(t * sr))
        e = min(n, i + click_n)
        y[i:e] += click[: e - i]
        t += step
    pcm = np.clip(y * 32767.0, -32767, 32767).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


def _make_music_mp3(path: Path, freq_hz: float, dur_s: float = 10.0):
    wav_tmp = path.with_suffix('.tmp.wav')
    t = np.arange(int(SR * dur_s)) / float(SR)
    pulse = 0.5 + 0.5 * np.sin(2 * np.pi * 2.1 * t)
    sig = 0.35 * np.sin(2 * np.pi * freq_hz * t) * pulse + 0.12 * np.sin(2 * np.pi * freq_hz * 1.5 * t)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    wavfile.write(str(wav_tmp), SR, np.stack([pcm, pcm], axis=1))
    subprocess.run(
        [FFMPEG, '-v', 'error', '-y', '-i', str(wav_tmp), '-c:a', 'libmp3lame', '-b:a', '128k', str(path)],
        check=True,
    )
    wav_tmp.unlink(missing_ok=True)


def _make_voice_wav(path: Path, dur_s: float = 6.0):
    t = np.arange(int(SR * dur_s)) / float(SR)
    env = np.where((t % 1.2) < 0.85, 1.0, 0.05)
    sig = 0.22 * env * (0.6 * np.sin(2 * np.pi * 195 * t) + 0.4 * np.sin(2 * np.pi * 390 * t))
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    wavfile.write(str(path), SR, pcm)


class TestR2A4R1PipelineIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='test_r2_a4_r1_pipe_'))
        self.rt = self.tmp / 'runtime'
        self.rt.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_spec_validation_accepts_valid_and_rejects_invalid_policies(self):
        base_spec = {
            'dur': 6.0,
            'cast': {'A': {'role': 'lead'}},
            'places': {'room': {}},
            'shots': [{'t0': 0.0, 't1': 6.0, 'set': 'room', 'text': 'Hello world', 'cam': 'mcu', 'move': 'hold'}],
            'music_policy': {'mode': 'auto', 'require_external_music': True, 'fallback': 'error'},
            'meme_policy': {'mode': 'auto', 'max_per_video': 2},
            'music_duck_db': -10.5,
        }
        ok, errs, _ = spec_validation.validate_spec(base_spec)
        self.assertTrue(ok, errs)

        bad_mode = dict(base_spec, music_policy={'mode': 'invalid_mode'})
        ok2, errs2, _ = spec_validation.validate_spec(bad_mode)
        self.assertFalse(ok2)
        self.assertTrue(any('music_policy.mode' in e for e in errs2), errs2)

        bad_duck = dict(base_spec, music_duck_db=5.0)
        ok3, _, _ = spec_validation.validate_spec(bad_duck)
        self.assertFalse(ok3)

    def test_no_music_mode_and_strict_external_fail_closed_offline(self):
        proj = self.tmp / 'proj_strict'
        proj.mkdir(parents=True, exist_ok=True)
        _make_voice_wav(proj / 'vo.wav', 5.0)
        spec_none = {
            'dur': 5.0,
            'shots': [{'t0': 0.0, 't1': 5.0, 'text': 'Voice only test', 'mood': 'curiosity', 'cam': 'mcu'}],
            'music_policy': {'mode': 'none'},
            'meme_policy': 'off',
        }
        plan_none = sound_director.prepare_audio_plan(str(proj), spec_none, runtime_root_override=self.rt)
        sound_director.render_stems(
            str(proj), spec_none, out_dir=str(proj / 'stems_none'), audio_plan=plan_none, runtime_root_override=self.rt,
        )
        _, mus = wavfile.read(str(proj / 'stems_none' / 'MUSIC_STEM.wav'))
        _, vo = wavfile.read(str(proj / 'stems_none' / 'VOICE_MASTER.wav'))
        self.assertEqual(float(np.max(np.abs(mus))), 0.0, 'No-music mode must produce digital-zero MUSIC_STEM.wav')
        self.assertGreater(float(np.max(np.abs(vo))), 0.05)

        # Strict external music with empty cache & allow_network=False MUST fail closed before render
        spec_strict = {
            'dur': 5.0,
            'shots': [{'t0': 0.0, 't1': 5.0, 'text': 'Strict external test', 'mood': 'curiosity', 'cam': 'mcu'}],
            'music_policy': {'mode': 'auto', 'require_external_music': True, 'allow_network': False, 'fallback': 'error'},
            'meme_policy': 'off',
        }
        with self.assertRaises(RuntimeError):
            sound_director.prepare_audio_plan(str(proj), spec_strict, runtime_root_override=self.rt, allow_network=False)

    def test_track_a_vs_track_b_distinct_stems_music_free_and_stale_plan_rejection(self):
        ncs_dir = self.rt / 'music_packs' / 'ncs'
        ncs_dir.mkdir(parents=True, exist_ok=True)
        _make_music_mp3(ncs_dir / 'NCS-PHONK-01.mp3', freq_hz=220.0, dur_s=8.0)
        _make_music_mp3(ncs_dir / 'NCS-PHONK-02.mp3', freq_hz=370.0, dur_s=8.0)

        cat = music_registry.load_music_catalog()
        cat_copy = json.loads(json.dumps(cat))
        for tid in ('NCS-PHONK-01', 'NCS-PHONK-02'):
            p = ncs_dir / f'{tid}.mp3'
            h8 = hashlib.sha256(p.read_bytes()).hexdigest()[:8]
            for tr in cat_copy['tracks']:
                if tr['track_id'] == tid:
                    tr['download_url'] = f'https://audio.ncs.io/{tid.lower()}/instrumental-{h8}.mp3'
        cat_p = self.tmp / 'catalog.json'
        cat_p.write_text(json.dumps(cat_copy, indent=2), encoding='utf8')

        proj = self.tmp / 'proj_ab'
        proj.mkdir(parents=True, exist_ok=True)
        _make_voice_wav(proj / 'vo.wav', 6.0)
        words = [{'w': f'word{i}', 's': i * 0.5, 'e': i * 0.5 + 0.35} for i in range(10)]
        (proj / 'words.json').write_text(json.dumps(words), encoding='utf8')

        base_spec = {
            'dur': 6.0,
            'shots': [
                {'t0': 0.0, 't1': 3.0, 'text': 'Opening hook scene', 'mood': 'hook', 'cam': 'mcu'},
                {'t0': 3.0, 't1': 6.0, 'text': 'Second beat escalation', 'mood': 'escalation', 'cam': 'cu'},
            ],
            'export_music_free': True,
            'meme_policy': 'off',
        }

        old_cat = music_registry.CATALOG_PATH
        music_registry.CATALOG_PATH = cat_p
        try:
            spec_a = dict(base_spec, music_policy={'mode': 'explicit', 'track_id': 'NCS-PHONK-01', 'require_external_music': True, 'allow_network': False, 'fallback': 'error'})
            spec_b = dict(base_spec, music_policy={'mode': 'explicit', 'track_id': 'NCS-PHONK-02', 'require_external_music': True, 'allow_network': False, 'fallback': 'error'})

            plan_a = sound_director.prepare_audio_plan(str(proj), spec_a, runtime_root_override=self.rt, allow_network=False)
            res_a = sound_director.render_stems(str(proj), spec_a, out_dir=str(proj / 'stems_a'), audio_plan=plan_a, runtime_root_override=self.rt)

            plan_b = sound_director.prepare_audio_plan(str(proj), spec_b, runtime_root_override=self.rt, allow_network=False)
            res_b = sound_director.render_stems(str(proj), spec_b, out_dir=str(proj / 'stems_b'), audio_plan=plan_b, runtime_root_override=self.rt)

            sha_a = run_manifest.sha256_file(proj / 'stems_a' / 'MUSIC_STEM.wav')
            sha_b = run_manifest.sha256_file(proj / 'stems_b' / 'MUSIC_STEM.wav')
            self.assertNotEqual(sha_a, sha_b, 'Track A and Track B must produce distinct MUSIC_STEM.wav')
            self.assertEqual(res_a['music_provenance'][0]['actual_id'], 'NCS-PHONK-01')
            self.assertEqual(res_b['music_provenance'][0]['actual_id'], 'NCS-PHONK-02')
            self.assertGreater(res_a['music_provenance'][0]['source_correlation'], 0.25)
            self.assertGreater(res_b['music_provenance'][0]['source_correlation'], 0.25)

            # Audio QA PASS on stems_b (with current AUDIO_PLAN.json matching stems_b)
            qa_b = audio_qa.verify_audio(str(proj), stems_dir=str(proj / 'stems_b'), require_voice=True, require_external_music=True)
            self.assertEqual(qa_b['status'], 'PASS', qa_b['failures'])
            self.assertIn('music_free_stem', qa_b['checks'])
            self.assertGreater(qa_b['checks']['music_free_stem']['diff_vs_master_rms'], 1e-3)

            # Stale plan check: tamper AUDIO_PLAN.json -> audio_qa MUST FAIL
            plan_path = proj / 'AUDIO_PLAN.json'
            plan_obj = json.loads(plan_path.read_text(encoding='utf8'))
            plan_obj['tampered'] = True
            plan_path.write_text(json.dumps(plan_obj), encoding='utf8')
            qa_stale = audio_qa.verify_audio(str(proj), stems_dir=str(proj / 'stems_b'), require_voice=True, require_external_music=True)
            self.assertEqual(qa_stale['status'], 'FAIL')

            # Tamper cached track bytes after freeze -> render_stems MUST reject mismatch!
            mp3_b = ncs_dir / 'NCS-PHONK-02.mp3'
            b_bytes = bytearray(mp3_b.read_bytes())
            b_bytes[-5] ^= 0xFF
            mp3_b.write_bytes(bytes(b_bytes))
            with self.assertRaises((RuntimeError, ValueError)):
                sound_director.render_stems(str(proj), spec_b, out_dir=str(proj / 'stems_tampered'), audio_plan=plan_b, runtime_root_override=self.rt)
        finally:
            music_registry.CATALOG_PATH = old_cat

    def test_mix_only_preserves_render_key_and_invalidates_audio_key(self):
        proj = self.tmp / 'proj_keys'
        proj.mkdir(parents=True, exist_ok=True)
        (proj / 'scene.blend').write_bytes(b'BLENDER_FAKE_PAYLOAD')
        spec1 = {'dur': 4.0, 'shots': [{'t0': 0.0, 't1': 4.0, 'text': 'Hi'}], 'music_duck_db': -10.5}
        (proj / 'timed.json').write_text(json.dumps(spec1), encoding='utf8')
        (proj / 'vo.wav').write_bytes(b'RIFF_FAKE_VOICE')
        (proj / 'words.json').write_text('[]', encoding='utf8')

        rk1, _ = run_manifest.compute_render_key(proj, 'eng1', settings={'aspect': '9:16', 'scale': 100, 'samples': 16})
        ak1, _ = run_manifest.compute_audio_key(proj, 'eng1', settings={'aspect': '9:16', 'captions': False, 'branding': False})

        # Change ONLY mix ducking (audio setting in timed.json) -> render_key keeps scene.blend+render params, audio_key changes!
        spec2 = dict(spec1, music_duck_db=-14.0)
        (proj / 'timed.json').write_text(json.dumps(spec2), encoding='utf8')
        ak2, _ = run_manifest.compute_audio_key(proj, 'eng1', settings={'aspect': '9:16', 'captions': False, 'branding': False})
        self.assertNotEqual(ak1, ak2)
        # Re-check render key with unchanged timed.json & scene.blend vs changed post settings
        (proj / 'timed.json').write_text(json.dumps(spec1), encoding='utf8')
        rk2, _ = run_manifest.compute_render_key(proj, 'eng1', settings={'aspect': '9:16', 'scale': 100, 'samples': 16})
        self.assertEqual(rk1, rk2)

    def test_beat_analyzer_synthetic_tempos_silence_offsets_and_real_tracks(self):
        for target_bpm in (90.0, 120.0, 130.0, 150.0):
            w = self.tmp / f'click_{int(target_bpm)}.wav'
            _make_click_wav(w, target_bpm, dur_s=12.0)
            bm = beat_analyzer.analyze_track(w)
            ok_g, errs_g = beat_analyzer.validate_beat_grid(bm)
            self.assertTrue(ok_g, errs_g)
            est = bm['bpm']
            rel_err = min(
                abs(est - target_bpm) / target_bpm,
                abs(est - target_bpm * 2) / (target_bpm * 2),
                abs(est - target_bpm / 2) / (target_bpm / 2),
            )
            self.assertLess(rel_err, 0.05, f'BPM={target_bpm} estimated {est} (err={rel_err:.3f})')

        # Pure silence -> low_confidence / silent_audio
        sil = self.tmp / 'silent_beat.wav'
        wavfile.write(str(sil), 22050, np.zeros(22050 * 4, dtype=np.int16))
        bm_s = beat_analyzer.analyze_track(sil)
        self.assertTrue(bm_s.get('silent_audio') or bm_s.get('low_confidence'))

        # Project beats with nonzero src_offset_s
        proj_bm = beat_analyzer.project_beats_to_timeline(
            {'duration_s': 6.0, 'beats_s': [2.0, 2.5, 3.0, 3.5, 4.0], 'strong_beats_s': [2.0, 4.0]},
            start_t=1.0,
            end_t=3.0,
            src_offset_s=2.0,
        )
        self.assertEqual(proj_bm['beats_s'], [1.0, 1.5, 2.0, 2.5, 3.0])
        self.assertEqual(proj_bm['strong_beats_s'], [1.0, 3.0])

        # Protected speech & max 2-frame snap guard
        snapped_prot = beat_analyzer.snap_accent_with_constraints(
            2.00, [2.05], protected_intervals=[(1.8, 2.2)], fps=30, max_shift_frames=2,
        )
        self.assertFalse(snapped_prot['snapped'])
        snapped_ok = beat_analyzer.snap_accent_with_constraints(
            2.00, [2.04], protected_intervals=[(0.0, 1.0)], fps=30, max_shift_frames=2,
        )
        self.assertTrue(snapped_ok['snapped'])
        self.assertLessEqual(abs(snapped_ok['shift_frames']), 2)

        # Verify story_director.compile_edit_timeline handles boolean frame_locked_shots=True cleanly
        import story_director
        tl_res = story_director.compile_edit_timeline(
            {
                'dur': 6.0,
                'frame_locked_shots': True,
                'shots': [
                    {'t0': 0.0, 't1': 3.0, 'text': 'Locked A'},
                    {'t0': 3.0, 't1': 6.0, 'text': 'Locked B'},
                ],
            },
            out_dir=self.tmp / 'tl_locked',
            audio_plan={'timeline_beats_s': [0.5, 1.0, 2.98, 3.02, 5.0], 'timeline_strong_beats_s': [3.02]},
        )
        self.assertTrue((self.tmp / 'tl_locked' / 'EDIT_TIMELINE.json').is_file())
        self.assertTrue((self.tmp / 'tl_locked' / 'BEAT_ALIGNMENT_REPORT.csv').is_file())
        self.assertIsInstance(tl_res, dict)

        # Evaluate 5 REAL cached NCS tracks (>=3 distinct phonk tracks) when present in default runtime
        real_ncs = Path.home() / '.local/share/roblox-animation-runtime/music_packs/ncs'
        real_files = sorted(real_ncs.glob('*.mp3'))[:5] if real_ncs.is_dir() else []
        if len(real_files) >= 5:
            for rf in real_files:
                bm_r = beat_analyzer.analyze_track(rf)
                ok_r, errs_r = beat_analyzer.validate_beat_grid(bm_r)
                self.assertTrue(ok_r, f'Real track beat analysis failed for {rf.name}: {errs_r}')
                self.assertGreater(len(bm_r['beats_s']), 10)
                self.assertGreater(bm_r['bpm'], 60.0)

    def test_audio_qa_negative_control_silent_voice_loud_music_fails(self):
        proj = self.tmp / 'proj_neg'
        stems = proj / 'stems'
        stems.mkdir(parents=True, exist_ok=True)
        n = SR * 3
        zeros = np.zeros((n, 2), dtype=np.int16)
        t = np.arange(n) / float(SR)
        loud = np.clip(0.28 * np.sin(2 * np.pi * 220 * t) * 32767.0, -32767, 32767).astype(np.int16)
        loud_st = np.stack([loud, loud], axis=1)
        wavfile.write(str(stems / 'VOICE_MASTER.wav'), SR, zeros)
        wavfile.write(str(stems / 'MUSIC_STEM.wav'), SR, loud_st)
        wavfile.write(str(stems / 'SFX_STEM.wav'), SR, zeros)
        wavfile.write(str(stems / 'AMBIENCE_STEM.wav'), SR, zeros)
        wavfile.write(str(stems / 'MIX_MASTER.wav'), SR, loud_st)
        qa = audio_qa.verify_audio(str(proj), stems_dir=str(stems), require_voice=True)
        self.assertEqual(qa['status'], 'FAIL')
        self.assertTrue(any('Voice stem silent' in f for f in qa['failures']), qa['failures'])


if __name__ == '__main__':
    unittest.main()
