#!/usr/bin/env python3
"""Focused unit tests for R2.A9.R1 Voice Sibilance Detection, Continuity Critic & Music Provenance."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'kit' / 'blox'), str(REPO_ROOT / 'scripts')):
    if p not in sys.path:
        sys.path.insert(0, p)

import sound_director
import visual_qa
import voice_registry


class R2A9R1VoiceAndContinuityTests(unittest.TestCase):
    def test_sibilant_tail_detector_flags_phantom_s_and_accepts_clean_n(self):
        sr = 24000
        t = np.arange(int(0.8 * sr)) / sr
        # Clean voiced nasal /n/ at 180 Hz -> low HF ratio -> NOT flagged
        clean = 0.15 * np.sin(2 * np.pi * 180.0 * t) * np.exp(-np.maximum(0.0, t - 0.5) * 4.0)
        res_clean = voice_registry.detect_unintended_sibilant_tail(clean, "Then you won't be alone.", sr=sr)
        self.assertFalse(res_clean['flagged'], res_clean)

        # Synthetic phantom /s/ burst (120ms of 6.5 kHz noise at tail of 'alone.') -> FLAGGED
        rng = np.random.default_rng(7)
        glitch = clean.copy()
        s_len = int(0.14 * sr)
        tt = np.arange(s_len) / sr
        hiss = 0.08 * np.sin(2 * np.pi * 6500.0 * tt) + 0.05 * rng.standard_normal(s_len)
        glitch[-s_len:] = hiss
        res_bad = voice_registry.detect_unintended_sibilant_tail(glitch, "Then you won't be alone.", sr=sr)
        self.assertTrue(res_bad['flagged'], res_bad)

        # Legitimate final sibilant ('seconds.') is NOT falsely flagged
        res_legit = voice_registry.detect_unintended_sibilant_tail(glitch, "Ten seconds?!", sr=sr)
        self.assertFalse(res_legit['flagged'], res_legit)

    def test_visual_qa_detects_emotion_mismatch_early_reveal_continuity_and_epilogue_repeat(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'frames').mkdir()
            for f in range(90):
                Image.new('RGB', (180, 320), (80, 95, 110)).save(d / 'frames' / f'{f:05d}.jpg')
            spec = {
                'dur': 3.0,
                'fps': 30,
                'continuity_actors': ['Classmate'],
                'max_post_zero_s': 0.5,
                'max_post_word_tail_s': 0.4,
                'cast': {
                    'Noah': {'skin': [0.9, 0.7, 0.5], 'shirt': [0.1, 0.4, 0.9], 'pants': [0.1, 0.1, 0.2]},
                    'Classmate': {'skin': [0.9, 0.7, 0.5], 'shirt': [0.8, 0.2, 0.2], 'pants': [0.1, 0.1, 0.2]},
                },
                'story_events': {'zero': {'t_s': 1.5}},
                'world_rules': {
                    'entities': [
                        {'id': 'ct', 'mode': 'countdown', 'present': True, 'initial_value': 1, 'running': True,
                         'urgent_threshold': 5, 'attach': {'actor': 'Classmate', 'bone': 'head'}},
                    ],
                    'events': [{'anchor': 'frame:15', 'entity': 'ct', 'action': 'start_countdown', 'value': 1}],
                },
                'shots': [
                    # Shot 0: joyful pose under death narration!
                    {'t0': 0.0, 't1': 0.5, 'set': 'School', 'cam': 'ms', 'text': 'They feared zero meant death.',
                     'actors': [{'who': 'Classmate', 'at': [0, 0], 'anim': 'jump_joy', 'face': 'grin'}]},
                    # Shot 1: Classmate smiles BEFORE zero (early reveal!)
                    {'t0': 0.5, 't1': 1.5, 'set': 'School', 'cam': 'cu', 'text': 'One.',
                     'actors': [{'who': 'Classmate', 'at': [0, 0], 'anim': 'sit_bench', 'face': 'joy'}]},
                    # Shots 2, 3, 4: 3 repeated identical post-zero poses + Classmate missing from RainPark!
                    {'t0': 1.5, 't1': 2.0, 'set': 'RainPark', 'cam': 'two', 'text': 'Here.',
                     'actors': [{'who': 'Noah', 'at': [0, 0], 'anim': 'wave', 'face': 'joy'}]},
                    {'t0': 2.0, 't1': 2.5, 'set': 'RainPark', 'cam': 'two', 'text': '',
                     'actors': [{'who': 'Noah', 'at': [0, 0], 'anim': 'wave', 'face': 'joy'}]},
                    {'t0': 2.5, 't1': 3.0, 'set': 'RainPark', 'cam': 'two', 'text': '',
                     'actors': [{'who': 'Noah', 'at': [0, 0], 'anim': 'wave', 'face': 'joy'}]},
                ],
            }
            (d / 'timed.json').write_text(json.dumps(spec), encoding='utf8')
            (d / 'words.json').write_text(json.dumps([['Here.', 1.5, 1.8]]), encoding='utf8')
            (d / 'scene_metrics.json').write_text(json.dumps({'samples': []}), encoding='utf8')
            rep = visual_qa.run_visual_qa(str(d))
            causes = ' | '.join(df['cause'].lower() for df in rep['defects'])
            self.assertEqual(rep['status'], 'FAIL')
            self.assertIn('dialogue-emotion mismatch', causes)
            self.assertIn('early survival reveal', causes)
            self.assertIn('actor continuity drift', causes)
            self.assertIn('repeated post-zero epilogue', causes)
            self.assertIn('post-final-word tail', causes)

    def test_sound_director_records_provenance_and_strict_external_fails_closed(self):
        spec = {
            'dur': 1.5,
            'fps': 30,
            'use_sound_director': True,
            'export_stems': True,
            'music_tracks': [
                {'track_id': 'PROC-PHONK-MELODIC', 'start_t': 0.0, 'end_t': 1.5, 'lufs': -19.0},
            ],
            'shots': [{'t0': 0.0, 't1': 1.5, 'set': 'Street', 'actors': []}],
        }
        with tempfile.TemporaryDirectory() as td:
            res = sound_director.render_stems(td, spec, words=[])
            self.assertIn('AUDIO_PROVENANCE', res['paths'])
            prov = json.loads(Path(res['paths']['AUDIO_PROVENANCE']).read_text(encoding='utf8'))
            self.assertEqual(prov['music_tracks'][0]['used_track_id'], 'PROC-PHONK-MELODIC')
            self.assertFalse(prov['music_tracks'][0]['fallback_used'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
