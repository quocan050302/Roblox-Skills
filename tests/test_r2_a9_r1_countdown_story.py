#!/usr/bin/env python3
"""Focused unit & negative-control tests for R2.A9.R1 Countdown Engine & Story Timeline."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'kit' / 'blox'), str(REPO_ROOT / 'scripts')):
    if p not in sys.path:
        sys.path.insert(0, p)

import story_director
import world_rules


def _base_crisis_spec(fps=30):
    """Build a valid 16s episode with 10s continuous crisis countdown starting at frame 90 (t=3.0s)."""
    return {
        'dur': 16.0,
        'fps': fps,
        'strict_countdown_gate': True,
        'cast': {
            'Noah': {'skin': [0.95, 0.78, 0.62], 'shirt': [0.16, 0.44, 0.90], 'pants': [0.14, 0.16, 0.22]},
            'Classmate': {'skin': [0.90, 0.72, 0.54], 'shirt': [0.84, 0.18, 0.22], 'pants': [0.16, 0.19, 0.26]},
        },
        'places': {
            'School': {'kind': 'outdoor', 'floor': 'pavers', 'wall': 'sky'},
            'RainPark': {'kind': 'outdoor', 'floor': 'grass', 'wall': 'sky'},
        },
        'world_rules': {
            'entities': [
                {'id': 'noah_timer', 'mode': 'countdown', 'present': False, 'initial_value': None,
                 'attach': {'actor': 'Noah', 'bone': 'head'}},
                {'id': 'peer_life', 'mode': 'countdown', 'format': 'auto_timer', 'present': True,
                 'initial_value': 42 * 365 * 86400 + 118 * 86400, 'running': True},
                {'id': 'classmate_timer', 'mode': 'countdown', 'format': 'auto_timer', 'present': True,
                 'initial_value': 4 * 3600 + 12 * 60, 'running': True,
                 'color': '#38bdf8', 'urgent_color': '#ff2222', 'urgent_threshold': 10,
                 'auto_dissolve_at_zero': True, 'zero_hold_frames': 3, 'enforce_zero_hold': True,
                 'locked_start_frame': 90, 'locked_zero_frame': 390,
                 'attach': {'actor': 'Classmate', 'bone': 'head'}},
            ],
            'events': [
                # Explicit afternoon time-skip transition into continuous 10s red crisis at frame 90 (3.0s)
                {'anchor': 'shot:1+0.0', 'entity': 'classmate_timer', 'action': 'start_countdown',
                 'value': 10, 'time_skip': True, 'locked_frame': 90},
            ],
        },
        'shots': [
            {'t0': 0.0, 't1': 3.0, 'set': 'School', 'cam': 'two', 'text': 'School setup.',
             'actors': [{'who': 'Noah', 'at': [-1, 0]}, {'who': 'Classmate', 'at': [1, 0]}]},
            {'t0': 3.0, 't1': 7.0, 'set': 'RainPark', 'cam': 'mcu', 'text': 'Ten seconds?!',
             'actors': [{'who': 'Classmate', 'at': [1, 0]}, {'who': 'Noah', 'at': [-1, 0]}]},
            {'t0': 7.0, 't1': 10.0, 'set': 'RainPark', 'cam': 'cu', 'text': 'What if I disappear?',
             'actors': [{'who': 'Classmate', 'at': [1, 0]}, {'who': 'Noah', 'at': [-1, 0]}]},
            {'t0': 10.0, 't1': 13.0, 'set': 'RainPark', 'cam': 'two', 'text': 'Three. Two. One.',
             'actors': [{'who': 'Classmate', 'at': [1, 0]}, {'who': 'Noah', 'at': [-1, 0]}]},
            {'t0': 13.0, 't1': 16.0, 'set': 'RainPark', 'cam': 'mcu', 'text': "I'm still here?",
             'actors': [{'who': 'Classmate', 'at': [1, 0]}, {'who': 'Noah', 'at': [-1, 0]}]},
        ],
    }


class R2A9R1CountdownStoryTests(unittest.TestCase):
    def test_exact_301_frame_ten_second_countdown_and_zero_hold_dissolve(self):
        spec = _base_crisis_spec(fps=30)
        ent = spec['world_rules']['entities'][2]
        evs = spec['world_rules']['events']

        # School ordinary hours formatting
        st_school = world_rules.evaluate_countdown_at_frame(ent, evs, 0, fps=30, timeline=spec)
        self.assertEqual(world_rules.format_rule_display(st_school), '04h 12m')
        self.assertEqual(world_rules.active_rule_color(st_school), '#38bdf8')

        # Long-unit ordinary peer formatting (years + days)
        st_peer = world_rules.evaluate_countdown_at_frame(spec['world_rules']['entities'][1], evs, 0, fps=30, timeline=spec)
        self.assertEqual(world_rules.format_rule_display(st_peer), '42y 118d')

        # Crisis T=frame 90..Z=frame 390 (301 inclusive frames, exact 30-frame steps)
        f0 = 90
        for sec in range(10, 0, -1):
            offset = (10 - sec) * 30
            st_first = world_rules.evaluate_countdown_at_frame(ent, evs, f0 + offset, fps=30, timeline=spec)
            st_last = world_rules.evaluate_countdown_at_frame(ent, evs, f0 + offset + 29, fps=30, timeline=spec)
            self.assertEqual(world_rules.format_rule_display(st_first), f'00:{sec:02d}')
            self.assertEqual(world_rules.format_rule_display(st_last), f'00:{sec:02d}')
            self.assertEqual(world_rules.active_rule_color(st_first), '#ff2222')
            self.assertFalse(st_first['dissolved'])

        # Zero Z = f0 + 300 = 390: visible 00:00 for 3 frames (390, 391, 392), dissolved at 393
        for zf in (390, 391, 392):
            st_z = world_rules.evaluate_countdown_at_frame(ent, evs, zf, fps=30, timeline=spec)
            self.assertEqual(world_rules.format_rule_display(st_z), '00:00')
            self.assertTrue(st_z['present'])
            self.assertFalse(st_z['dissolved'])
        st_diss = world_rules.evaluate_countdown_at_frame(ent, evs, 393, fps=30, timeline=spec)
        self.assertTrue(st_diss['dissolved'])
        self.assertFalse(st_diss['present'])
        self.assertIsNone(world_rules.format_rule_display(st_diss))

        ok, errs, qa = world_rules.validate_countdown_schedule(spec, fps=30)
        self.assertTrue(ok, errs)
        info = qa['entities']['classmate_timer']
        self.assertEqual(info['crisis_start_frame'], 90)
        self.assertEqual(info['zero_frame'], 390)
        self.assertEqual(info['zero_hold_frames'], 3)
        self.assertEqual(info['dissolve_frame'], 393)

    def test_negative_control_baseline_frozen_00_05_rejected(self):
        """Replay the exact R2 baseline defect: static red 00:05 frozen across multiple cuts."""
        spec = _base_crisis_spec(fps=30)
        spec['world_rules']['entities'][2] = {
            'id': 'boy_timer', 'mode': 'countdown', 'format': 'mm:ss',
            'present': True, 'initial_value': 5, 'running': False,
            'urgent_threshold': 5, 'attach': {'actor': 'Classmate', 'bone': 'head'},
        }
        spec['world_rules']['events'] = [
            {'anchor': 'shot:3+0.0', 'entity': 'boy_timer', 'action': 'start_countdown', 'value': 5},
        ]
        ok, errs, _ = world_rules.validate_countdown_schedule(spec, fps=30)
        self.assertFalse(ok)
        self.assertTrue(any('frozen' in e.lower() for e in errs), errs)

    def test_negative_controls_reset_premature_dissolve_wrong_fz_hidden_and_blender_mismatch(self):
        # 1. Reset after cut without time_skip
        s_reset = _base_crisis_spec()
        s_reset['world_rules']['events'].append(
            {'anchor': 'shot:2+0.0', 'entity': 'classmate_timer', 'action': 'start_countdown', 'value': 10}
        )
        ok, errs, _ = world_rules.validate_countdown_schedule(s_reset, fps=30)
        self.assertFalse(ok)
        self.assertTrue(any('reset' in e.lower() for e in errs), errs)

        # 2. Premature dissolve before 00:00
        s_early = _base_crisis_spec()
        s_early['world_rules']['events'].append(
            {'anchor': 'frame:300', 'entity': 'classmate_timer', 'action': 'dissolve'}
        )
        ok, errs, _ = world_rules.validate_countdown_schedule(s_early, fps=30)
        self.assertFalse(ok)
        self.assertTrue(any('before reaching 00:00' in e.lower() for e in errs), errs)

        # 3. Shifted locked_zero_frame
        s_shift = _base_crisis_spec()
        s_shift['world_rules']['entities'][2]['locked_zero_frame'] = 360
        ok, errs, _ = world_rules.validate_countdown_schedule(s_shift, fps=30)
        self.assertFalse(ok)
        self.assertTrue(any('locked_zero_frame' in e for e in errs), errs)

        # 4. Missing actor
        s_actor = _base_crisis_spec()
        s_actor['world_rules']['entities'][2]['attach']['actor'] = 'GhostActor'
        ok, errs, _ = world_rules.validate_countdown_schedule(s_actor, fps=30)
        self.assertFalse(ok)
        self.assertTrue(any('missing actor' in e.lower() for e in errs), errs)

        # 5. Timer hidden across crisis beats (Classmate absent from shots 1..3)
        s_hid = _base_crisis_spec()
        for idx in (1, 2, 3):
            s_hid['shots'][idx]['actors'] = [{'who': 'Noah', 'at': [-1, 0]}]
        ok, errs, _ = world_rules.validate_countdown_schedule(s_hid, fps=30)
        self.assertFalse(ok)
        self.assertTrue(any('hidden' in e.lower() for e in errs), errs)

        # 6. Blender evaluated rig label mismatch against trace
        s_bl = _base_crisis_spec()
        bad_bl = [{'frame': 120, 'rules': {'classmate_timer': {'visible': True, 'blender_label': '00:05'}}}]
        ok, errs, _ = world_rules.validate_countdown_schedule(s_bl, fps=30, blender_eval_rows=bad_bl)
        self.assertFalse(ok)
        self.assertTrue(any('blender mismatch' in e.lower() for e in errs), errs)

    def test_export_rule_trace_and_story_event_timeline(self):
        spec = _base_crisis_spec()
        spec['story_events'] = {
            'world_rule_setup': {'t_s': 0.0, 'rule_state': 'Noah absent, peers visible', 'viewer_learns': 'Noah has no timer'},
            'conflict': {'t_s': 1.5, 'rule_state': 'Classmate 04h 12m', 'viewer_learns': 'Bully mocks Noah'},
            'crisis_start': {'t_s': 3.0, 'rule_state': 'Classmate 00:10 red', 'viewer_learns': 'Bully timer turns red'},
            'zero': {'t_s': 13.0, 'rule_state': 'Classmate 00:00 -> dissolve', 'viewer_learns': 'Countdown hits zero'},
            'survival_reveal': {'t_s': 13.1, 'rule_state': 'Timer dissolved, actor alive', 'viewer_learns': 'Zero is not death'},
            'meaning_reveal': {'t_s': 14.2, 'rule_state': 'No timer needed', 'viewer_learns': 'Noah was the reason'},
            'end': {'t_s': 16.0, 'rule_state': 'Closed', 'viewer_learns': 'Resolution complete'},
        }
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / 'RULE_EVENT_TRACE.csv'
            qa_p = Path(td) / 'WORLD_RULES_QA.json'
            qa = world_rules.export_rule_event_trace(spec, csv_p, qa_p, fps=30)
            self.assertTrue(qa['ok'])
            self.assertTrue(csv_p.is_file() and qa_p.is_file())
            with csv_p.open(encoding='utf8') as _cf:
                rows = list(csv.DictReader(_cf))
            crisis_rows = [r for r in rows if r['entity_id'] == 'classmate_timer' and 90 <= int(r['frame']) <= 390]
            self.assertEqual(len(crisis_rows), 301)

            tl_p = Path(td) / 'STORY_EVENT_TIMELINE.json'
            se_doc = story_director.build_story_event_timeline(spec, world_rule_qa=qa, out_path=tl_p)
            self.assertTrue(se_doc['causal_order_ok'])
            self.assertTrue(tl_p.is_file())

            # Early reveal negative control
            spec['story_events']['survival_reveal']['t_s'] = 11.0
            se_bad = story_director.build_story_event_timeline(spec, world_rule_qa=qa)
            self.assertFalse(se_bad['causal_order_ok'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
