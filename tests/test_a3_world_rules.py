#!/usr/bin/env python3
"""Unit tests for A3 Visible World Rules, Generic Tracks, and Strict Spec Validation."""
import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'kit' / 'blox'))
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

import anim_tracks
import spec_validation
import world_rules


class A3WorldRulesAndTracksTests(unittest.TestCase):
    def test_track_interpolation_step_linear_ease_and_anchors(self):
        tl = {'shots': [{'t0': 0.0, 't1': 2.0}, {'t0': 2.0, 't1': 5.0}], 'beats': {'drop': 'shot:1+0.5'}}
        tr_lin = {'interp': 'linear', 'keys': [{'t': 0.0, 'v': [0.0, 0.0, 0.0]}, {'anchor': 'beat:drop', 'v': [5.0, 0.0, 10.0]}]}
        self.assertEqual(anim_tracks.resolve_event_time('beat:drop', tl), 2.5)
        mid = anim_tracks.evaluate_track(tr_lin, 1.25, tl)
        self.assertAlmostEqual(mid[0], 2.5, places=4)
        self.assertAlmostEqual(mid[2], 5.0, places=4)

        tr_step = {'interp': 'step', 'keys': [{'t': 0.0, 'v': 10}, {'t': 2.0, 'v': 20}]}
        self.assertEqual(anim_tracks.evaluate_track(tr_step, 1.99, tl), 10)
        self.assertEqual(anim_tracks.evaluate_track(tr_step, 2.0, tl), 20)

        tr_ease = {'interp': 'ease', 'keys': [{'t': 0.0, 'v': 0.0}, {'t': 1.0, 'v': 10.0}]}
        self.assertAlmostEqual(anim_tracks.evaluate_track(tr_ease, 0.5, tl), 5.0, places=4)
        self.assertLess(anim_tracks.evaluate_track(tr_ease, 0.2, tl), 2.0)

    def test_rotated_world_transform_composition(self):
        pos, yaw = anim_tracks.compose_world_transform((1.0, 0.0, 2.0), 15.0, parent_loc=(10.0, 5.0, 0.0), parent_yaw_deg=90.0)
        self.assertAlmostEqual(pos[0], 10.0, places=5)
        self.assertAlmostEqual(pos[1], 6.0, places=5)
        self.assertAlmostEqual(pos[2], 2.0, places=5)
        self.assertAlmostEqual(yaw, 105.0, places=5)

    def test_countdown_five_to_zero_exact_ticks_and_dissolve_across_cuts(self):
        ent = {
            'id': 'boy_timer',
            'mode': 'countdown',
            'present': True,
            'initial_value': 5,
            'running': False,
            'format': 'mm:ss',
            'auto_dissolve_at_zero': True,
            'zero_hold_s': 0.3,
        }
        tl = {'shots': [{'t0': 0.0, 't1': 2.0}, {'t0': 2.0, 't1': 8.0}]}
        evs = [{'entity': 'boy_timer', 'anchor': 'shot:1', 'transition': 'start_countdown', 'value': 5}]
        # Held at 00:05 before shot 1 starts
        s_pre = world_rules.evaluate_rule_entity(ent, evs, 1.5, timeline=tl)
        self.assertEqual(world_rules.format_rule_display(s_pre), '00:05')
        # Exact 1-second integer countdown 5..0 across [2.0 .. 7.0]
        for k in range(6):
            st = world_rules.evaluate_rule_entity(ent, evs, 2.0 + k + 0.05, timeline=tl)
            self.assertEqual(world_rules.format_rule_display(st), f'00:0{5 - k}')
            self.assertTrue(st['present'])
            self.assertFalse(st['dissolved'])
        # Auto-dissolves after zero_hold_s (7.3s)
        s_post = world_rules.evaluate_rule_entity(ent, evs, 7.35, timeline=tl)
        self.assertFalse(s_post['present'])
        self.assertTrue(s_post['dissolved'])
        self.assertIsNone(world_rules.format_rule_display(s_post))

    def test_absence_is_distinct_from_zero(self):
        ent_absent = {'id': 'noah_absent', 'mode': 'countdown', 'present': False, 'initial_value': None}
        ent_zero = {'id': 'zero_timer', 'mode': 'countdown', 'present': True, 'initial_value': 0, 'running': False}
        s_abs = world_rules.evaluate_rule_entity(ent_absent, [], 1.0)
        s_zero = world_rules.evaluate_rule_entity(ent_zero, [], 1.0)
        self.assertFalse(s_abs['present'])
        self.assertIsNone(world_rules.format_rule_display(s_abs))
        self.assertTrue(s_zero['present'])
        self.assertEqual(world_rules.format_rule_display(s_zero), '00:00')

    def test_counter_increment_and_symbol_change(self):
        ent_coin = {'id': 'coins', 'mode': 'counter', 'present': True, 'initial_value': 0, 'prefix': '$'}
        evs = [
            {'entity': 'coins', 't': 1.0, 'transition': 'increment', 'delta': 100},
            {'entity': 'coins', 't': 2.5, 'transition': 'increment', 'delta': 100},
        ]
        self.assertEqual(world_rules.format_rule_display(world_rules.evaluate_rule_entity(ent_coin, evs, 0.5)), '$0')
        self.assertEqual(world_rules.format_rule_display(world_rules.evaluate_rule_entity(ent_coin, evs, 1.5)), '$100')
        self.assertEqual(world_rules.format_rule_display(world_rules.evaluate_rule_entity(ent_coin, evs, 3.0)), '$200')

        ent_sym = {'id': 'mark', 'mode': 'symbol', 'present': True, 'initial_symbol': '?'}
        evs_s = [{'entity': 'mark', 't': 1.0, 'transition': 'change_symbol', 'symbol': 'OK'}]
        self.assertEqual(world_rules.format_rule_display(world_rules.evaluate_rule_entity(ent_sym, evs_s, 0.2)), '?')
        self.assertEqual(world_rules.format_rule_display(world_rules.evaluate_rule_entity(ent_sym, evs_s, 1.2)), 'OK')

    def test_validator_rejects_invalid_specs(self):
        base = {
            'dur': 2.0,
            'fps': 30,
            'cast': {'A': {'skin': [0.9, 0.7, 0.5], 'shirt': [0.1, 0.4, 0.8], 'pants': [0.1, 0.1, 0.2]}},
            'places': {'P': {'kind': 'outdoor', 'ground': 'pavers', 'backdrop': 'trees'}},
            'shots': [{'t0': 0.0, 't1': 2.0, 'set': 'P', 'cam': 'ws', 'actors': [{'who': 'A', 'at': [0, 0], 'anim': 'idle', 'face': 'smile'}]}],
        }
        ok, errs, _ = spec_validation.validate_spec(base)
        self.assertTrue(ok, errs)

        # NaN rejection
        bad_nan = dict(base, dur=float('nan'))
        self.assertFalse(spec_validation.validate_spec(bad_nan)[0])

        # Invalid anim rejection
        bad_anim = dict(base, shots=[{'t0': 0.0, 't1': 2.0, 'set': 'P', 'cam': 'ws', 'actors': [{'who': 'A', 'at': [0, 0], 'anim': 'backflip_fake'}]}])
        self.assertFalse(spec_validation.validate_spec(bad_anim)[0])

        # Shot gap rejection
        bad_gap = dict(base, dur=3.0, shots=[
            {'t0': 0.0, 't1': 1.0, 'set': 'P', 'actors': []},
            {'t0': 1.5, 't1': 3.0, 'set': 'P', 'actors': []},
        ])
        self.assertFalse(spec_validation.validate_spec(bad_gap)[0])

        # Parent cycle rejection
        bad_cyc = dict(base, anim_props={
            'r1': {'kind': 'generic_track', 'parent': 'r2'},
            'r2': {'kind': 'generic_track', 'parent': 'r1'},
        })
        self.assertFalse(spec_validation.validate_spec(bad_cyc)[0])

        # Out-of-bounds rule event rejection
        bad_ev = dict(base, world_rules={
            'entities': [{'id': 't1', 'mode': 'countdown', 'initial_value': 5}],
            'events': [{'entity': 't1', 't': 9.0, 'transition': 'dissolve'}],
        })
        self.assertFalse(spec_validation.validate_spec(bad_ev)[0])

    def test_remap_time_by_shots(self):
        old_s = [{'t0': 0.0, 't1': 2.0}, {'t0': 2.0, 't1': 4.0}]
        new_s = [{'t0': 0.0, 't1': 3.0}, {'t0': 3.0, 't1': 6.0}]
        self.assertAlmostEqual(anim_tracks.remap_time_by_shots(1.0, old_s, new_s), 1.5, places=3)
        self.assertAlmostEqual(anim_tracks.remap_time_by_shots(3.0, old_s, new_s), 4.5, places=3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
