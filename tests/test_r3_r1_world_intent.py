"""R3.R1 A2 Tests: Universal World Spec 1.1, Strict Non-Fallback Director, Polygon Regions & Nav Validation."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import world_director
from kit.blox.world import terrain_adapter, world_schema


class R3R1WorldIntentTests(unittest.TestCase):
    def test_unknown_free_text_never_silently_falls_back_to_valley_or_night(self):
        for prompt in (
            'A submerged underwater coral school inside a glass dome',
            'A busy corner market street with striped shopfronts',
            'An ancient floating volcano forge with lava aqueducts',
        ):
            res = world_director.resolve_world_from_intent(prompt)
            self.assertEqual(res['status'], 'NEEDS_WORLD_SPEC', f'Unexpected fallback for {prompt!r}: {res}')
            self.assertFalse(res['fallback_used'])
            self.assertIsNone(res['world_spec'])

        # Explicit recipe IDs still resolve cleanly
        ok_res = world_director.resolve_world_from_intent('wb01_two_seasons_bridge')
        self.assertEqual(ok_res['status'], 'EXACT_RECIPE')
        self.assertEqual(ok_res['world_spec']['layout'], 'two_biome_valley')

    def test_compose_universal_world_produces_four_distinct_non_template_worlds(self):
        w_uw = world_director.compose_universal_world(
            world_id='test_underwater_school',
            layout='underwater_habitat',
            seed=410,
            regions=[
                {'id': 'outer_reef', 'biome': 'coral_reef', 'medium': 'underwater', 'x_range': [-55, 55], 'y_range': [-55, 55]},
                {'id': 'dome_classroom', 'biome': 'reef_interior_dry', 'medium': 'indoor',
                 'polygon': [[-12, -4], [12, -4], [14, 14], [-14, 14]]},
            ],
            buildings=[
                {'id': 'reef_hall', 'family': 'reef_dome_hall', 'at': [0, 8], 'size': [16, 14, 10], 'open_front_interior': True},
            ],
            water={'enabled': True, 'mode': 'underwater_canopy', 'water_z': 24.0, 'optics_preset': 'lagoon'},
            weather={'wind_strength': 0.25, 'zones': [{'kind': 'bubbles', 'region_id': 'outer_reef', 'z_min': 0.5, 'z_max': 20.0, 'count': 48}]},
            world_events=[{'id': 'ev_caustic', 'action': 'water_caustic_pulse', 't0': 4.0, 't1': 7.5, 'value': 1.0}],
            required_semantic_evidence={'region_ids': ['outer_reef', 'dome_classroom'], 'event_ids': ['ev_caustic']},
        )
        w_mkt = world_director.compose_universal_world(
            world_id='test_market_street',
            layout='urban_street_block',
            seed=520,
            regions=[
                {'id': 'cobble_road', 'biome': 'urban_cobble', 'medium': 'air', 'x_range': [-55, 55], 'y_range': [-6, 6]},
                {'id': 'market_row', 'biome': 'market_plaza', 'medium': 'air', 'x_range': [-55, 55], 'y_range': [6, 40]},
            ],
            buildings=[
                {'id': 'shop_bakery', 'family': 'market_shopfront', 'at': [-12, 14], 'size': [10, 8, 8], 'open_front_interior': True},
                {'id': 'shop_grocer', 'family': 'market_shopfront', 'at': [10, 14], 'size': [10, 8, 8]},
            ],
            world_events=[{'id': 'ev_sun', 'action': 'sunlight_shift', 't0': 3.5, 't1': 7.0, 'value': 0.9}],
            required_semantic_evidence={'region_ids': ['cobble_road', 'market_row'], 'event_ids': ['ev_sun']},
        )
        w_val = world_director.build_summer_winter_valley_world(seed=101, grid_size=40)
        w_isl = world_director.build_floating_islands_world(seed=202, grid_size=40)

        layouts = {w['layout'] for w in (w_uw, w_mkt, w_val, w_isl)}
        self.assertEqual(len(layouts), 4)
        for w in (w_uw, w_mkt, w_val, w_isl):
            ok, errs, _warns, norm = world_schema.validate_world_spec(w)
            self.assertTrue(ok, f'Universal world {w["world_id"]} invalid: {errs}')
            self.assertEqual(norm['schema_version'], '1.1')

        # Verify polygon region mask in underwater world truly distinguishes dome interior vs outer reef!
        f_uw = terrain_adapter.build_terrain_field(w_uw)
        self.assertEqual(f_uw.sample_region_id(0.0, 6.0), 'dome_classroom')
        self.assertEqual(f_uw.sample_region_id(-30.0, -25.0), 'outer_reef')
        self.assertGreater(f_uw.sample_biome_winter(0.0, 6.0), 0.75)
        self.assertLess(f_uw.sample_biome_winter(-30.0, -25.0), 0.25)

    def test_navigation_graph_rejects_solid_building_piercing(self):
        raw_bad = {
            'schema_version': '1.1',
            'world_id': 'test_nav_pierce',
            'layout': 'urban_street_block',
            'seed': 11,
            'regions': [{'id': 'street', 'biome': 'urban_cobble', 'x_range': [-40, 40], 'y_range': [-40, 40]}],
            'buildings': [{'id': 'solid_wall', 'family': 'market_shopfront', 'at': [0.0, 0.0], 'size': [10.0, 10.0, 8.0], 'open_front_interior': False}],
            'navigation_graph': {
                'nodes': [{'id': 'a', 'at': [-12.0, 0.0]}, {'id': 'b', 'at': [12.0, 0.0]}],
                'edges': [{'from': 'a', 'to': 'b'}],
            },
        }
        ok, errs, _warns, _ = world_schema.validate_world_spec(raw_bad)
        self.assertFalse(ok)
        self.assertTrue(any('solid building' in e for e in errs), f'Expected solid-piercing error, got {errs}')
        with self.assertRaises(ValueError):
            world_director.compose_universal_world(
                world_id='test_nav_pierce', layout='urban_street_block', seed=11,
                regions=raw_bad['regions'], buildings=raw_bad['buildings'], navigation_graph=raw_bad['navigation_graph'],
            )

    def test_intent_artifacts_export(self):
        w = world_director.build_summer_winter_valley_world(seed=101, grid_size=40)
        spec = {
            'title': 'Two Seasons',
            'world': w,
            'cast': {'Hero': {}},
            'shots': [{'t0': 0.0, 't1': 4.0, 'set': 'WorldValley', 'world_cam': {'mode': 'aerial_establish'}, 'actors': [{'who': 'Hero', 'at': [-10.0, 0.0]}]}],
        }
        with tempfile.TemporaryDirectory() as td:
            res = world_director.export_world_intent_artifacts(Path(td), spec)
            for k in ('world_intent', 'world_spec', 'coverage_csv', 'continuity_json'):
                self.assertTrue(Path(res[k]).is_file(), f'Missing artifact {k}')
            ok_cov, _rows, errs = world_director.validate_story_world_coverage(spec)
            self.assertTrue(ok_cov, f'Coverage errors: {errs}')


if __name__ == '__main__':
    unittest.main()
