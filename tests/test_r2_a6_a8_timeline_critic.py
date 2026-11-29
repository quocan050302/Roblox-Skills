#!/usr/bin/env python3
"""Unit tests for R2.A6-A8 edit timeline, rule state trace, and music-free dual stem export."""
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts'))
import sound_director
import story_director


class R2TimelineAndDualExportTests(unittest.TestCase):
    def test_compile_edit_timeline_traces_noah_absence_and_monotonic_countdown(self):
        spec = {
            'dur': 6.0,
            'fps': 30,
            'style': 'ROBLOX_CLASSIC_STORY_R2',
            'cast': {'Noah': {'hair': 'messy'}, 'LonelyBoy': {'hair': 'beanie'}},
            'world_rules': {
                'entities': [
                    {'id': 'noah_timer', 'mode': 'countdown', 'present': False, 'initial_value': None},
                    {'id': 'boy_timer', 'mode': 'countdown', 'format': 'mm:ss', 'present': True,
                     'initial_value': 3, 'running': False, 'auto_dissolve_at_zero': True, 'zero_hold_s': 0.25},
                ],
                'events': [
                    {'anchor': 'shot:1+0.0', 'entity': 'boy_timer', 'action': 'start_countdown', 'value': 3},
                ],
            },
            'shots': [
                {'t0': 0.0, 't1': 1.5, 'set': 'Street', 'cam': 'two', 'text': 'Hook', 'speaker': 'NARRATOR'},
                {'t0': 1.5, 't1': 6.0, 'set': 'Park', 'cam': 'mcu', 'text': 'Three. Two. One.', 'speaker': 'NARRATOR'},
            ],
        }
        bm = {'bpm': 120.0, 'tempo_confidence': 0.9, 'beats_s': [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]}
        with tempfile.TemporaryDirectory() as td:
            tl = story_director.compile_edit_timeline(spec, beat_map=bm, out_dir=Path(td))
            self.assertFalse(tl['rule_state_trace']['noah_timer']['ever_visible'])
            self.assertEqual(tl['rule_state_trace']['boy_timer']['labels_sequence'], ['00:03', '00:02', '00:01', '00:00'])
            self.assertTrue((Path(td) / 'EDIT_TIMELINE.json').is_file())
            self.assertTrue((Path(td) / 'BEAT_ALIGNMENT_REPORT.csv').is_file())
            self.assertTrue((Path(td) / 'RULE_STATE_TRACE.json').is_file())

    def test_sound_director_exports_music_free_stem_with_procedural_tracks(self):
        spec = {
            'dur': 2.0,
            'fps': 30,
            'use_sound_director': True,
            'export_stems': True,
            'export_music_free': True,
            'music_tracks': [
                {'track_id': 'PROC-PHONK-MELODIC', 'start_t': 0.0, 'end_t': 2.0, 'lufs': -19.0},
            ],
            'shots': [{'t0': 0.0, 't1': 2.0, 'set': 'Street', 'mood': 'roblox_day', 'actors': []}],
        }
        with tempfile.TemporaryDirectory() as td:
            res = sound_director.render_stems(td, spec, words=[])
            self.assertIn('MIX_MUSIC_FREE', res['paths'])
            self.assertTrue(Path(res['paths']['MIX_MUSIC_FREE']).is_file())
            self.assertTrue((Path(td) / 'stems' / 'MUSIC_CREDITS.txt').is_file())


if __name__ == '__main__':
    unittest.main()
