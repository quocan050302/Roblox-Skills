#!/usr/bin/env python3
"""Stage A7 tests: License enforcement, safe zip extraction, deduplication, deterministic SFX lookup,
sound_director stem export, cue onset alignment, voice-only silent detection, and legacy compatibility.
"""
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for p in (str(SCRIPTS_DIR), str(REPO_ROOT / 'kit')):
    if p not in sys.path:
        sys.path.insert(0, p)

import sfx_registry
import sound_director
import audio_qa
from blox import post as blox_post


class A7SfxAndSoundDirectorTests(unittest.TestCase):
    def test_license_rejection_for_unverified_or_nc_pack(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(PermissionError):
                sfx_registry.import_pack({
                    'pack_id': 'bad_nc',
                    'license': 'CC-BY-NC-4.0',
                    'root_dir': td,
                })
            with self.assertRaises(PermissionError):
                sfx_registry.import_pack({
                    'pack_id': 'bad_unknown',
                    'license': 'UNKNOWN',
                    'root_dir': td,
                })

    def test_safe_zip_extraction_blocks_path_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / 'evil.zip'
            with zipfile.ZipFile(zp, 'w') as zf:
                zf.writestr('../escape.wav', b'not-audio')
            with self.assertRaises(ValueError):
                sfx_registry.safe_extract_zip(zp, Path(td) / 'out')

    def test_exact_and_near_duplicate_deduplication(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / 'tick_a.wav'
            p2 = Path(td) / 'tick_a_copy.wav'
            p3 = Path(td) / 'boom_unique.wav'
            t = np.arange(12000) / 48000.0
            a1 = (np.sin(2 * np.pi * 2200 * t) * np.exp(-t * 25) * 0.7 * 32767).astype(np.int16)
            a3 = (np.sin(2 * np.pi * 65 * t) * np.exp(-t * 6) * 0.7 * 32767).astype(np.int16)
            wavfile.write(str(p1), 48000, a1)
            wavfile.write(str(p2), 48000, a1)  # exact duplicate renamed
            wavfile.write(str(p3), 48000, a3)
            cat = sfx_registry.build_catalog(
                [{
                    'pack_id': 'test_cc0',
                    'license': 'CC0-1.0',
                    'source_url': 'local://test',
                    'revision': 'v1',
                    'attribution': 'test',
                    'root_dir': td,
                }],
                include_procedural=False,
            )
            self.assertEqual(cat['summary']['total_scanned_valid'], 3)
            self.assertEqual(cat['summary']['unique_ready_assets'], 2)
            self.assertEqual(cat['summary']['exact_duplicates_removed'], 1)

    def test_hash_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'pack1' / 'hit.wav'
            p.parent.mkdir(parents=True)
            t = np.arange(8000) / 48000.0
            wavfile.write(str(p), 48000, (np.sin(2 * np.pi * 400 * t) * 0.6 * 32767).astype(np.int16))
            asset = {
                'id': 'TEST-1',
                'source_kind': 'external_cc0_pack',
                'rel_path': 'pack1/hit.wav',
                'sha256': '0' * 64,
            }
            with self.assertRaises(RuntimeError):
                sfx_registry.resolve_asset_audio(asset, packs_root=Path(td))

    def test_deterministic_find_sfx_and_procedural_bank(self):
        cat = sfx_registry.build_catalog([], include_procedural=True)
        self.assertGreaterEqual(cat['summary']['procedural_ready'], 150)
        a1 = sfx_registry.find_sfx('timer_dissolve', category='magic_transform', seed=42, catalog=cat)
        a2 = sfx_registry.find_sfx('timer_dissolve', category='magic_transform', seed=42, catalog=cat)
        self.assertIsNotNone(a1)
        self.assertEqual(a1['id'], a2['id'])

    def test_stems_export_onset_sync_and_silent_voice_detection(self):
        with tempfile.TemporaryDirectory() as td:
            # Create valid 3.5s VO tone simulating speech
            sr = 24000
            t = np.arange(int(3.5 * sr)) / float(sr)
            env = np.where((t > 0.15) & (t < 2.9), 1.0, 0.0)
            vo = (np.sin(2 * np.pi * 240 * t) * env * 0.35 * 32767).astype(np.int16)
            wavfile.write(os.path.join(td, 'vo.wav'), sr, vo)
            words = [['Three', 0.2, 0.7], ['Two', 1.2, 1.7], ['One', 2.2, 2.7]]
            json.dump(words, open(os.path.join(td, 'words.json'), 'w'))
            spec = {
                'dur': 3.5,
                'use_sound_director': True,
                'music': [[0, 'rain_melancholy'], [1, 'emotional_warm']],
                'world_rules': {
                    'entities': [
                        {'id': 'boy_timer', 'mode': 'countdown', 'present': True, 'initial_value': 3,
                         'running': True, 'start_t': 0.2, 'auto_dissolve_at_zero': True, 'zero_hold_s': 0.1}
                    ],
                    'events': [],
                },
                'shots': [
                    {'t0': 0.0, 't1': 2.0, 'set': 'Park', 'weather': 'rain', 'actors': []},
                    {'t0': 2.0, 't1': 3.5, 'set': 'Park', 'weather': 'none', 'actors': []},
                ],
                'places': {'Park': {'ground': 'grass'}},
            }
            cues = sound_director.build_sound_plan(spec, word_timings=words)
            self.assertTrue(any(c['semantic_reason'] == 'timer_dissolve_shimmer' for c in cues))
            res = sound_director.render_stems(td, spec, cues=cues, words=words)
            for k in ('VOICE_MASTER', 'MUSIC_STEM', 'SFX_STEM', 'AMBIENCE_STEM', 'MIX_MASTER', 'SOUND_CUE_SHEET'):
                self.assertTrue(os.path.isfile(res['paths'][k]), k)
            qa = audio_qa.verify_audio(td, require_voice=True)
            self.assertEqual(qa['status'], 'PASS', qa)
            self.assertTrue(len(qa['checks']['hard_event_onset_checks']) >= 1)

            # Negative control: silent VO stem must FAIL even with music + ambience present!
            wavfile.write(os.path.join(td, 'vo.wav'), sr, np.zeros(int(3.5 * sr), dtype=np.int16))
            sound_director.render_stems(td, spec, cues=cues, words=words)
            qa_bad = audio_qa.verify_audio(td, require_voice=True)
            self.assertEqual(qa_bad['status'], 'FAIL')

    def test_legacy_sfx_names_and_non_phonk_motifs(self):
        rng = np.random.default_rng(1)
        for nm in ('whoosh', 'pop', 'ding', 'tick', 'heartbeat', 'metal_clank', 'eddy_whir'):
            a = blox_post.sfx_asset(nm, rng)
            self.assertGreater(len(a), 100)
        for motif in ('mystery_piano', 'rain_melancholy', 'emotional_warm', 'wonder_reveal'):
            sec = blox_post.section(motif, 2.5, seed=0)
            self.assertEqual(sec.shape[1], 2)
            self.assertGreater(float(np.abs(sec).max()), 0.01)


if __name__ == '__main__':
    unittest.main()
