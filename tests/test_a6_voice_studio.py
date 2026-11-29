#!/usr/bin/env python3
"""Stage A6 tests: 40-profile Voice Studio catalog, tensor blends, speaker attribution,
cache invalidation, supplied voice preservation, anchor retiming, and offline synthesis.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'

import numpy as np
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for p in (str(SCRIPTS_DIR), str(REPO_ROOT / 'kit')):
    if p not in sys.path:
        sys.path.insert(0, p)

import voice_registry
import voice_director
import voice_adapters


class A6VoiceStudioTests(unittest.TestCase):
    def test_catalog_structure_and_distinct_profiles(self):
        hc = voice_registry.healthcheck()
        self.assertEqual(hc['total_profiles'], 40)
        self.assertEqual(hc['unique_pretrained_speakers'], 28)
        self.assertEqual(hc['unique_tensor_blend_designs'], 12)
        self.assertEqual(hc['ready_profiles'], 40)
        profs = voice_registry.list_profiles()
        ids = [p['id'] for p in profs]
        self.assertEqual(len(set(ids)), 40)
        # Ensure zero duplicate speaker_id/blend specs across all 40 profiles
        spec_hashes = [p['spec_hash'] for p in profs]
        self.assertEqual(len(set(spec_hashes)), 40)

    def test_unsupported_locale_and_missing_profile_rejected(self):
        with self.assertRaises(ValueError):
            voice_registry.resolve_voice('narrator', language='vi-VN')
        with self.assertRaises(KeyError):
            voice_registry.resolve_voice('nonexistent_alien_voice_xyz', language='en-US')

    def test_casting_director_distinct_and_preserves_overrides(self):
        roles = [
            {'name': 'NARRATOR', 'archetype': 'narrator'},
            {'name': 'Noah', 'archetype': 'protagonist'},
            {'name': 'Classmate', 'archetype': 'classmate'},
            {'name': 'Boy', 'archetype': 'scared_boy'},
        ]
        c1 = voice_director.cast_roles(roles, seed=42)
        self.assertEqual(c1['distinct_profile_count'], 4)
        self.assertEqual(c1['roles']['NARRATOR']['profile_id'], 'RBX-NR-01')
        self.assertEqual(c1['roles']['Noah']['profile_id'], 'RBX-YM-02')
        self.assertEqual(c1['roles']['Classmate']['profile_id'], 'RBX-YM-06')
        self.assertEqual(c1['roles']['Boy']['profile_id'], 'RBX-YM-05')

        # Explicit user override respected
        c2 = voice_director.cast_roles(roles, preferences={'NARRATOR': 'RBX-NR-02'}, seed=42)
        self.assertEqual(c2['roles']['NARRATOR']['profile_id'], 'RBX-NR-02')
        self.assertTrue(c2['roles']['NARRATOR']['explicit_override'])

    def test_validate_voice_artifact_rejects_silent_and_non_monotonic(self):
        with tempfile.TemporaryDirectory() as td:
            silent_wav = os.path.join(td, 'silent.wav')
            wavfile.write(silent_wav, 24000, np.zeros(24000, dtype=np.int16))
            ok, info = voice_registry.validate_voice_artifact(silent_wav)
            self.assertFalse(ok)
            self.assertTrue(any('silent' in e.lower() for e in info['errors']))

            tone_wav = os.path.join(td, 'tone.wav')
            t = np.arange(24000) / 24000.0
            wavfile.write(tone_wav, 24000, (np.sin(2 * np.pi * 220 * t) * 0.3 * 32767).astype(np.int16))
            bad_words = os.path.join(td, 'bad_words.json')
            json.dump([['hello', 0.5, 0.2]], open(bad_words, 'w'))
            ok2, info2 = voice_registry.validate_voice_artifact(tone_wav, bad_words)
            self.assertFalse(ok2)
            self.assertTrue(any('monotonic' in e.lower() for e in info2['errors']))

    def test_kokoro_offline_multi_speaker_blend_attribution_and_anchor_retime(self):
        with tempfile.TemporaryDirectory() as td:
            spec = {
                'dur': 4.0,
                'voice': 'RBX-NR-01',
                'tight_timing': True,
                'world_rules': {
                    'entities': [
                        {'id': 'boy_timer', 'mode': 'countdown', 'present': True, 'initial_value': 3,
                         'start_t': 1.5, 'start_anchor': 'shot:1+0.1'},
                    ],
                    'events': [{'t': 2.0, 'anchor': 'shot:2+0.0', 'entity': 'boy_timer', 'op': 'dissolve'}],
                },
                'shots': [
                    {'t0': 0.0, 't1': 1.5, 'text': 'Wait, where is yours?', 'voice': 'RBX-YM-06', 'speaker': 'Classmate',
                     'set': 'Park', 'actors': [{'who': 'Classmate', 'at': [0, 0], 'talk': [0, 99]}]},
                    {'t0': 1.5, 't1': 2.8, 'text': 'What if I disappear?', 'voice': 'RBX-YM-05', 'speaker': 'Boy',
                     'set': 'Park', 'actors': [{'who': 'Boy', 'at': [3, 0], 'talk': [0, 99]}]},
                    {'t0': 2.8, 't1': 4.0, 'text': "Then you won't be alone.", 'voice': 'RBX-YM-02', 'speaker': 'Noah',
                     'set': 'Park', 'actors': [{'who': 'Noah', 'at': [-3, 0], 'talk': [0, 99]}]},
                ],
            }
            json.dump(spec, open(os.path.join(td, 'timed.json'), 'w'))
            voice_adapters.run_kokoro_project(td, tighten=True, device='cpu')

            # Verify vo.wav, legacy words.json, speaker-attributed voice_timing.json, and voice_manifest.json
            ok, metrics = voice_registry.validate_voice_artifact(
                os.path.join(td, 'vo.wav'),
                os.path.join(td, 'words.json'),
            )
            self.assertTrue(ok, metrics)
            vt = json.load(open(os.path.join(td, 'voice_timing.json')))
            speakers = {w['speaker'] for w in vt}
            self.assertEqual(speakers, {'Classmate', 'Boy', 'Noah'})
            voices = {w['voice_id'] for w in vt}
            self.assertEqual(voices, {'RBX-YM-06', 'RBX-YM-05', 'RBX-YM-02'})

            # Verify retimed anchors moved cleanly with shot boundaries
            retimed = json.load(open(os.path.join(td, 'timed.json')))
            s1_t0 = retimed['shots'][1]['t0']
            s2_t0 = retimed['shots'][2]['t0']
            self.assertAlmostEqual(retimed['world_rules']['entities'][0]['start_t'], round(s1_t0 + 0.1, 3), places=3)
            self.assertAlmostEqual(retimed['world_rules']['events'][0]['t'], round(s2_t0, 3), places=3)

            # Verify cache key invalidation when speed changes
            p = voice_registry.resolve_voice('RBX-YM-05')
            k1 = voice_adapters._line_cache_key(p, 'Hello', 1.0, True)
            k2 = voice_adapters._line_cache_key(p, 'Hello', 1.08, True)
            self.assertNotEqual(k1, k2)

    def test_supplied_recording_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            wav_p = os.path.join(td, 'vo.wav')
            t = np.arange(12000) / 24000.0
            sig = (np.sin(2 * np.pi * 330 * t) * 0.4 * 32767).astype(np.int16)
            wavfile.write(wav_p, 24000, sig)
            before_bytes = Path(wav_p).read_bytes()
            json.dump([['custom', 0.0, 0.4]], open(os.path.join(td, 'words.json'), 'w'))
            json.dump({'dur': 0.5, 'shots': [{'t0': 0.0, 't1': 0.5, 'text': 'ignored'}]}, open(os.path.join(td, 'timed.json'), 'w'))
            # Invoke CLI with default backend -> should auto-detect & preserve custom vo.wav
            import subprocess
            r = subprocess.run([sys.executable, str(SCRIPTS_DIR / 'voice_adapters.py'), td], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(Path(wav_p).read_bytes(), before_bytes)


if __name__ == '__main__':
    unittest.main()
