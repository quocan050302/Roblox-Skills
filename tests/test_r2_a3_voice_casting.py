#!/usr/bin/env python3
"""Unit tests for R2.A3 8 curated youthful US-English default roles and casting distinctness."""
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts'))
import voice_registry

CURATED_8 = (
    'RBX-NARRATOR-01', 'RBX-NARRATOR-02',
    'RBX-BOY-01', 'RBX-BOY-02', 'RBX-BOY-03',
    'RBX-GIRL-01', 'RBX-GIRL-02', 'RBX-GIRL-03',
)


class R2A3VoiceCastingTests(unittest.TestCase):
    def test_all_eight_curated_r2_roles_resolve_distinct_us_profiles(self):
        resolved = [voice_registry.resolve_voice(r) for r in CURATED_8]
        speaker_ids = [p['speaker_id'] for p in resolved]
        self.assertEqual(len(set(speaker_ids)), 8, f'Expected 8 distinct speakers, got {speaker_ids}')
        for r, p in zip(CURATED_8, resolved):
            self.assertEqual(p['locale'], 'en-US', f'{r} must be en-US')
            self.assertEqual(p['resolution'], 'r2_curated_role')
            self.assertEqual(p['alias_id'], r)
            # Ensure none of R1's rejected mature/gravelly leads slipped into R2 defaults
            self.assertNotIn(p['speaker_id'], ('am_michael', 'am_fenrir', 'bm_george'))

    def test_legacy_r1_profile_ids_preserved(self):
        for old_id in ('RBX-NR-01', 'RBX-NR-02', 'RBX-YM-01', 'RBX-YM-02', 'RBX-YM-05'):
            p = voice_registry.resolve_voice(old_id)
            self.assertEqual(p['id'], old_id)
            self.assertEqual(p['resolution'], 'catalog_id')


if __name__ == '__main__':
    unittest.main()
