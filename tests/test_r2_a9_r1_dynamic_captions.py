#!/usr/bin/env python3
"""Focused unit tests for R2.A9.R1 Opt-In Dynamic Captions (`rbx_dynamic_story`)."""
import json
import os
import subprocess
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

import captions
import post as blox_post


class R2A9R1DynamicCaptionsTests(unittest.TestCase):
    def test_captions_default_off_and_precedence_for_both_adapters(self):
        # Default OFF when spec has no captions key
        old_env = os.environ.pop('BLOX_CAPTIONS', None)
        try:
            self.assertFalse(blox_post._use_captions({}))
            self.assertTrue(blox_post._use_captions({'captions': True}))
            os.environ['BLOX_CAPTIONS'] = '0'
            self.assertFalse(blox_post._use_captions({'captions': True}))
            os.environ['BLOX_CAPTIONS'] = '1'
            self.assertTrue(blox_post._use_captions({'captions': False}))
        finally:
            if old_env is None:
                os.environ.pop('BLOX_CAPTIONS', None)
            else:
                os.environ['BLOX_CAPTIONS'] = old_env

        # Canonical run.py precedence check
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / 'timed.json').write_text(json.dumps({'dur': 1.0, 'shots': []}), encoding='utf8')
            out0 = json.loads(subprocess.check_output(
                [sys.executable, str(REPO_ROOT / 'scripts' / 'run.py'), td, '--print-effective-config'], text=True
            ))
            self.assertFalse(out0['config']['captions'])

            (Path(td) / 'timed.json').write_text(
                json.dumps({'dur': 1.0, 'captions': True, 'caption_style': 'rbx_dynamic_story', 'shots': []}),
                encoding='utf8',
            )
            out1 = json.loads(subprocess.check_output(
                [sys.executable, str(REPO_ROOT / 'scripts' / 'run.py'), td, '--print-effective-config'], text=True
            ))
            self.assertTrue(out1['config']['captions'])
            self.assertEqual(out1['config']['caption_style'], 'rbx_dynamic_story')

            out2 = json.loads(subprocess.check_output(
                [sys.executable, str(REPO_ROOT / 'scripts' / 'run.py'), td, '--no-captions', '--print-effective-config'], text=True
            ))
            self.assertFalse(out2['config']['captions'])

    def test_phrase_grouping_punctuation_unicode_no_overlap_and_no_speaker_leak(self):
        words = [
            {'word': '[NARRATOR]', 'start': 0.0, 'end': 0.05, 'shot_idx': 0, 'speaker': 'NARRATOR', 'provenance': 'native_kokoro'},
            {'word': 'In', 'start': 0.05, 'end': 0.18, 'shot_idx': 0, 'speaker': 'NARRATOR', 'provenance': 'native_kokoro'},
            {'word': 'this', 'start': 0.18, 'end': 0.34, 'shot_idx': 0, 'speaker': 'NARRATOR', 'provenance': 'native_kokoro'},
            {'word': 'world,', 'start': 0.34, 'end': 0.65, 'shot_idx': 0, 'speaker': 'NARRATOR', 'provenance': 'native_kokoro'},
            {'word': 'everyone', 'start': 0.68, 'end': 1.05, 'shot_idx': 0, 'speaker': 'NARRATOR', 'provenance': 'native_kokoro'},
            {'word': 'has', 'start': 1.05, 'end': 1.25, 'shot_idx': 0, 'speaker': 'NARRATOR', 'provenance': 'native_kokoro'},
            {'word': 'a', 'start': 1.25, 'end': 1.32, 'shot_idx': 0, 'speaker': 'NARRATOR', 'provenance': 'native_kokoro'},
            {'word': 'timer—', 'start': 1.32, 'end': 1.75, 'shot_idx': 0, 'speaker': 'NARRATOR', 'provenance': 'native_kokoro'},
            {'word': 'except', 'start': 1.78, 'end': 2.10, 'shot_idx': 0, 'speaker': 'NARRATOR', 'provenance': 'native_kokoro'},
            {'word': 'Noah.', 'start': 2.10, 'end': 2.55, 'shot_idx': 0, 'speaker': 'NARRATOR', 'provenance': 'native_kokoro'},
            {'word': 'Then', 'start': 3.00, 'end': 3.20, 'shot_idx': 1, 'speaker': 'Noah', 'provenance': 'native_kokoro'},
            {'word': 'you', 'start': 3.20, 'end': 3.35, 'shot_idx': 1, 'speaker': 'Noah', 'provenance': 'native_kokoro'},
            {'word': "won't", 'start': 3.35, 'end': 3.60, 'shot_idx': 1, 'speaker': 'Noah', 'provenance': 'native_kokoro'},
            {'word': 'be', 'start': 3.60, 'end': 3.72, 'shot_idx': 1, 'speaker': 'Noah', 'provenance': 'native_kokoro'},
            {'word': 'alone.', 'start': 3.72, 'end': 4.18, 'shot_idx': 1, 'speaker': 'Noah', 'provenance': 'native_kokoro'},
        ]
        cues = captions.build_caption_cues(words, spec={'dur': 4.5})
        self.assertGreaterEqual(len(cues), 4)
        # Never leaks [NARRATOR]
        self.assertFalse(any('[NARRATOR]' in c['text'] for c in cues))
        # Exact word coverage (excluding metadata tag)
        self.assertEqual(sum(c['word_count'] for c in cues), len(words) - 1)
        # Non-overlapping & monotonic & no early spoiler
        prev_e = 0.0
        for c in cues:
            self.assertGreaterEqual(c['start_s'], prev_e - 1e-4)
            self.assertGreater(c['end_s'], c['start_s'])
            self.assertAlmostEqual(c['start_s'], c['tokens'][0]['start'], places=3)
            prev_e = c['end_s']
        # Keyword highlights applied cleanly
        all_toks = [t for c in cues for t in c['tokens']]
        alone_tok = next(t for t in all_toks if 'alone' in t['word'].lower())
        timer_tok = next(t for t in all_toks if 'timer' in t['word'].lower())
        self.assertEqual(alone_tok['highlight'], 'accent')
        self.assertEqual(timer_tok['highlight'], 'accent')

    def test_render_aspect_scaling_safe_zone_timer_overlap_and_bad_timing(self):
        words = [
            {'word': 'Ten', 'start': 0.1, 'end': 0.4, 'shot_idx': 0, 'speaker': 'Classmate', 'provenance': 'custom_user'},
            {'word': 'seconds?!', 'start': 0.4, 'end': 0.9, 'shot_idx': 0, 'speaker': 'Classmate', 'provenance': 'custom_user'},
        ]
        cues = captions.build_caption_cues(words, spec={'dur': 1.2})
        # Render actual 9:16 (1080x1920 & 540x960 preview) and 16:9 (1920x1080) samples
        for W, H in ((1080, 1920), (540, 960), (1920, 1080)):
            base = Image.new('RGBA', (W, H), (24, 34, 52, 255))
            out_im, lay = captions.draw_dynamic_caption(base.copy(), cues[0], 0.15)
            self.assertTrue(lay['in_safe_zone'], f'Safe zone failed for {W}x{H}: {lay}')
            diff = np.abs(np.asarray(out_im, dtype=np.int16) - np.asarray(base, dtype=np.int16)).mean()
            self.assertGreater(diff, 0.2)

        with tempfile.TemporaryDirectory() as td:
            # 1. Clean pass with timer high above caption
            (Path(td) / 'scene_metrics.json').write_text(json.dumps({
                'samples': [{'frame': 10, 't': 0.33, 'rules': {'t1': {'visible': True, 'screen': [0.5, 0.80, 5.0]}}}]
            }), encoding='utf8')
            qa_ok = captions.validate_and_export_caption_qa(td, cues, 1080, 1920, spec={'dur': 1.2}, word_items=words, timing_provenance='custom_user')
            self.assertTrue(qa_ok['ok'], qa_ok['errors'])
            self.assertTrue((Path(td) / 'CAPTION_CUES.json').is_file())
            self.assertTrue((Path(td) / 'CAPTION_QA.csv').is_file())

            # 2. Timer overlap rejection (timer placed at screen_y=0.25 -> pixel y=1440 inside caption bbox!)
            (Path(td) / 'scene_metrics.json').write_text(json.dumps({
                'samples': [{'frame': 10, 't': 0.33, 'rules': {'t1': {'visible': True, 'screen': [0.5, 0.255, 5.0]}}}]
            }), encoding='utf8')
            qa_ov = captions.validate_and_export_caption_qa(td, cues, 1080, 1920, spec={'dur': 1.2}, word_items=words)
            self.assertFalse(qa_ov['ok'])
            self.assertTrue(any('overlaps visible overhead timer' in e for e in qa_ov['errors']))

            # 3. Missing words & stale timing rejection
            qa_empty = captions.validate_and_export_caption_qa(td, [], 1080, 1920, spec={'dur': 1.2}, word_items=[])
            self.assertFalse(qa_empty['ok'])
            qa_stale = captions.validate_and_export_caption_qa(td, cues, 1080, 1920, spec={'dur': 0.05}, word_items=words)
            self.assertFalse(qa_stale['ok'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
