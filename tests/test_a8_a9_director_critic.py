#!/usr/bin/env python3
"""Stage A8 & A9 tests: Story Director structured artifacts, camera/coverage validation,
Visual Critic objective defect detection (headroom, absent-rule, bloom, clash), and repair planner.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for p in (str(SCRIPTS_DIR), str(REPO_ROOT / 'kit')):
    if p not in sys.path:
        sys.path.insert(0, p)

import story_director
import visual_qa
import repair_plan


class A8A9DirectorAndCriticTests(unittest.TestCase):
    def test_story_director_exports_all_artifacts_and_checks_diversity(self):
        with tempfile.TemporaryDirectory() as td:
            spec = {
                'dur': 6.0,
                'voice': 'RBX-NR-01',
                'cast': {
                    'Noah': {'skin': [0.9, 0.7, 0.5]},
                    'Boy': {'skin': [0.85, 0.65, 0.5]},
                },
                'places': {'Park': {'kind': 'outdoor', 'ground': 'grass'}},
                'world_rules': {
                    'entities': [
                        {'id': 'boy_timer', 'mode': 'countdown', 'present': True, 'initial_value': 3, 'start_t': 1.0},
                        {'id': 'noah_absent', 'mode': 'countdown', 'present': False, 'initial_value': None},
                    ],
                    'events': [],
                },
                'shots': [
                    {'t0': 0.0, 't1': 1.5, 'set': 'Park', 'cam': 'est', 'move': 'push', 'speaker': 'NARRATOR', 'voice': 'RBX-NR-01', 'text': 'Line one.', 'actors': [{'who': 'Noah', 'at': [0, 0]}]},
                    {'t0': 1.5, 't1': 3.0, 'set': 'Park', 'cam': 'two', 'move': 'orbit', 'speaker': 'Boy', 'voice': 'RBX-YM-05', 'text': 'Line two.', 'actors': [{'who': 'Boy', 'at': [2, 0]}]},
                    {'t0': 3.0, 't1': 4.5, 'set': 'Park', 'cam': 'ots', 'move': 'lock', 'speaker': 'Noah', 'voice': 'RBX-YM-02', 'text': 'Line three.', 'actors': [{'who': 'Noah', 'at': [0, 0]}]},
                    {'t0': 4.5, 't1': 6.0, 'set': 'Park', 'cam': 'react', 'move': 'pull_out', 'speaker': 'NARRATOR', 'voice': 'RBX-NR-01', 'text': 'Line four.', 'actors': [{'who': 'Boy', 'at': [2, 0]}]},
                ],
            }
            res = story_director.build_story_artifacts(
                td, spec,
                story_bible={'title': 'Timer Story', 'world_rule': 'Countdown above heads'},
                beat_map=[{'beat': 'hook', 't0': 0.0, 't1': 3.0}, {'beat': 'payoff', 't0': 3.0, 't1': 6.0}],
            )
            self.assertEqual(res['status'], 'PASS', res)
            for req in ('STORY_BIBLE.json', 'BEAT_MAP.json', 'SHOT_PLAN.json', 'COVERAGE_LEDGER.json',
                        'CAMERA_PLAN.json', 'CASTING.json', 'AUDIO_PLAN.json', 'PRODUCTION_TIMELINE.json'):
                self.assertTrue((Path(td) / req).is_file(), req)

            # Negative control: monotonic single-camera 4-shot plan must FAIL diversity check
            bad_spec = json.loads(json.dumps(spec))
            for sh in bad_spec['shots']:
                sh['cam'] = 'cu'
            res_bad = story_director.build_story_artifacts(
                os.path.join(td, 'bad'), bad_spec,
                story_bible={'title': 'Bad'}, beat_map=[],
            )
            self.assertEqual(res_bad['status'], 'FAIL')
            self.assertTrue(any('diversity' in f.lower() for f in res_bad['failures']))

    def test_visual_qa_detects_headroom_absent_violation_and_builds_repair_plan(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fdir = d / 'frames'
            fdir.mkdir()
            # Generate 30 clean mid-grey frames
            for i in range(30):
                img = np.full((192, 108, 3), 110 + (i % 5), dtype=np.uint8)
                Image.fromarray(img).save(fdir / f'{i:05d}.jpg', quality=90)
            spec = {
                'dur': 1.0, 'fps': 30,
                'world_rules': {
                    'entities': [
                        {'id': 'boy_timer', 'mode': 'countdown', 'present': True, 'initial_value': 3},
                        {'id': 'noah_absent', 'mode': 'countdown', 'present': False, 'initial_value': None},
                    ],
                    'events': [],
                },
                'shots': [{'t0': 0.0, 't1': 1.0, 'cam': 'cu', 'mood': 'rainy', 'actors': []}],
            }
            (d / 'timed.json').write_text(json.dumps(spec), encoding='utf8')
            (d / 'clash.txt').write_text('', encoding='utf8')
            (d / 'compile.log').write_text('MISSING anims: []\n', encoding='utf8')

            # Inject 2 objective defects in scene_metrics.json: headroom clip (y=0.97) + absent rule visible!
            bad_metrics = {
                'samples': [{
                    'frame': 10, 'shot_idx': 0,
                    'rules': {
                        'boy_timer': {'visible': True, 'in_frame': True, 'screen': [0.5, 0.97, 5.0], 'label': '00:03'},
                        'noah_absent': {'visible': True, 'in_frame': True, 'screen': [0.3, 0.65, 5.0], 'label': '00:00'},
                    },
                }],
                'rule_tick_events': [{'t': 0.33, 'event': 'value_change'}],
            }
            (d / 'scene_metrics.json').write_text(json.dumps(bad_metrics), encoding='utf8')
            before = visual_qa.run_visual_qa(str(d), out_dir=str(d / 'qa_before'))
            self.assertEqual(before['status'], 'FAIL')
            self.assertEqual(before['summary']['rule_headroom_violations'], 1)
            self.assertEqual(before['summary']['absent_rule_violations'], 1)

            plan = repair_plan.build_repair_plan(before, iteration=1)
            self.assertEqual(len(plan['actions']), 2)
            self.assertTrue(plan['needs_scene_recompile'])

            # Apply repair to metrics -> re-verify -> PASS + generate before/after report
            good_metrics = {
                'samples': [{
                    'frame': 10, 'shot_idx': 0,
                    'rules': {
                        'boy_timer': {'visible': True, 'in_frame': True, 'screen': [0.5, 0.72, 5.0], 'label': '00:03'},
                        'noah_absent': {'visible': False, 'in_frame': False, 'screen': [0.3, 0.65, 5.0], 'label': None},
                    },
                }],
                'rule_tick_events': [{'t': 0.33, 'event': 'value_change'}],
            }
            (d / 'scene_metrics.json').write_text(json.dumps(good_metrics), encoding='utf8')
            after = visual_qa.run_visual_qa(str(d), out_dir=str(d / 'qa_after'))
            self.assertEqual(after['status'], 'PASS', after)
            md = repair_plan.write_before_after_report(before, after, plan, d / 'DEFECT_REPAIR_REPORT.md')
            self.assertTrue(md.is_file())
            self.assertIn('REPAIRED -> PASS', md.read_text(encoding='utf8'))


if __name__ == '__main__':
    unittest.main()
