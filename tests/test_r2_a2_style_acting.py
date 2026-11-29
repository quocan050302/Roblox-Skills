#!/usr/bin/env python3
"""Unit tests for R2.A2 style registry, fail-closed validation, and world_rules symbol alias."""
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts'))
sys.path.insert(0, str(REPO_ROOT / 'kit' / 'blox'))

import spec_validation
import style_registry
import world_rules


class R2A2StyleAndSchemaTests(unittest.TestCase):
    def test_style_registry_resolves_r2_and_fails_closed_on_unknown(self):
        r2 = style_registry.resolve_style_profile('ROBLOX_CLASSIC_STORY_R2')
        self.assertEqual(r2['id'], 'ROBLOX_CLASSIC_STORY_R2')
        self.assertGreater(r2['face_scale'], 1.1)
        v1 = style_registry.resolve_style_profile(None)
        self.assertEqual(v1['id'], 'ROBLOX_BLOX_V1')
        with self.assertRaises(ValueError):
            style_registry.resolve_style_profile('NONEXISTENT_STYLE_999')

    def test_spec_validation_accepts_r2_style_poses_hairs_and_rejects_unknown_style(self):
        base = {
            'dur': 4.0,
            'style': 'ROBLOX_CLASSIC_STORY_R2',
            'cast': {
                'Noah': {'skin': [0.95, 0.78, 0.62], 'shirt': [0.18, 0.48, 0.92], 'pants': [0.14, 0.16, 0.22], 'hair': 'messy', 'extras': ['hoodie', 'backpack']},
                'Classmate': {'skin': [0.92, 0.74, 0.56], 'shirt': [0.88, 0.22, 0.20], 'pants': [0.16, 0.18, 0.24], 'hair': 'cap_backwards', 'extras': ['varsity']},
                'LonelyBoy': {'skin': [0.90, 0.72, 0.56], 'shirt': [0.24, 0.54, 0.48], 'pants': [0.14, 0.16, 0.22], 'hair': 'beanie', 'extras': ['scarf']},
            },
            'places': {},
            'shots': [
                {'t0': 0.0, 't1': 2.0, 'set': 'Street', 'cam': 'two', 'mood': 'roblox_day',
                 'actors': [
                     {'who': 'Noah', 'at': [-1.0, 0.0], 'anim': 'check_overhead', 'face': 'curious'},
                     {'who': 'Classmate', 'at': [1.2, 0.0], 'anim': 'point_shock', 'face': 'suspicion'},
                 ]},
                {'t0': 2.0, 't1': 4.0, 'set': 'Park', 'cam': 'mcu', 'mood': 'rainy_r2',
                 'actors': [
                     {'who': 'LonelyBoy', 'at': [0.0, 0.0], 'anim': 'huddle_rain', 'face': 'shame'},
                     {'who': 'Noah', 'at': [-1.8, 0.0], 'anim': 'reach_comfort', 'face': 'empathy'},
                 ]},
            ],
        }
        ok, errs, _ = spec_validation.validate_spec(base, strict=True)
        self.assertTrue(ok, f'Expected valid R2 spec, got {errs}')

        bad = dict(base, style='FAKE_STYLE_XYZ')
        ok2, errs2, _ = spec_validation.validate_spec(bad, strict=True)
        self.assertFalse(ok2)
        self.assertTrue(any('spec.style' in e for e in errs2))

    def test_world_rules_symbol_accepts_both_initial_symbol_and_symbol_keys(self):
        st1 = world_rules.init_rule_state({'id': 'a', 'mode': 'symbol', 'present': True, 'initial_symbol': '23:41'})
        st2 = world_rules.init_rule_state({'id': 'b', 'mode': 'symbol', 'present': True, 'symbol': '14:32'})
        self.assertEqual(world_rules.format_rule_display(st1), '23:41')
        self.assertEqual(world_rules.format_rule_display(st2), '14:32')


if __name__ == '__main__':
    unittest.main()
