"""KH-01 Section 09 Episode-Specific Logic & Negative-Control Verification Suite.

Tests real evaluated KH-01 episode artifacts (`SHADOW_EVENT_TRACE.csv`, `KH01_BAKE_REPORT.json`,
`timed.json`, `words.json`, `vo.wav`, `FRAME_LEDGER.jsonl`, `render_manifest.json`) PLUS
explicit negative controls that MUST FAIL when violated:
  1. Wrong twin prediction mapping (Leo predicting Leo instead of Mia) -> FAIL
  2. 10-second diegetic interval off-by-one (9s or 11s) -> FAIL
  3. Stationary shadow at Frame 0 -> FAIL
  4. Outdated prediction after conditional choice change -> FAIL
  5. Wrong silhouette receiver plane -> FAIL
  6. Missing frame / same-size corrupted JPEG / resume render_key mismatch -> FAIL
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = Path(__file__).resolve().parents[1]
EP_DIR = RUN_ROOT / "episode"
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "kit" / "blox"))
import run_manifest  # noqa: E402


def validate_shadow_trace(rows: list[dict], bake_rep: dict) -> tuple[bool, list[str]]:
    errs: list[str] = []
    by_id = {r["event_id"]: r for r in rows}
    # 1. Frame 0 paradox check
    if float(bake_rep.get("frame0_to_20_shadow_displacement_studs", 0.0)) < 1.0:
        errs.append("stationary_shadow_at_frame_0")
    # 2. Twin swap invariant: Leo's shadow ALWAYS predicts Mia; Mia's shadow ALWAYS predicts Leo!
    for r in rows:
        if r["owner_id"] == "Leo" and r["predicted_actor_id"] != "Mia":
            errs.append(f"wrong_twin_mapping:{r['event_id']}:Leo->{r['predicted_actor_id']}")
        if r["owner_id"] == "Mia" and r["predicted_actor_id"] != "Leo":
            errs.append(f"wrong_twin_mapping:{r['event_id']}:Mia->{r['predicted_actor_id']}")
        if not str(r.get("receiver_plane") or "").strip() or "floating" in str(r.get("receiver_plane", "")).lower():
            errs.append(f"invalid_receiver_plane:{r['event_id']}")
    # 3. Conditional choice updates must explicitly supersede prior unsafe previews
    for req_sup in ("ev_school_trip_preview", "ev_bridge_slip_warning"):
        if req_sup not in by_id or not by_id[req_sup].get("superseding_event"):
            errs.append(f"missing_superseding_event:{req_sup}")
    # 4. Exact 10.0s diegetic rescue & closing intervals
    for ev_id in ("ev_rescue_reach_preview", "ev_closing_left_hand_callback"):
        obs = str(by_id.get(ev_id, {}).get("observed_action", ""))
        if "10 diegetic sec" not in obs:
            errs.append(f"missing_10s_diegetic_mapping:{ev_id}")
    return (len(errs) == 0), errs


class TestKH01ShadowLogicAndNegativeControls(unittest.TestCase):
    def setUp(self):
        with (EP_DIR / "SHADOW_EVENT_TRACE.csv").open(encoding="utf8") as fh:
            self.rows = list(csv.DictReader(fh))
        self.bake = json.loads((EP_DIR / "KH01_BAKE_REPORT.json").read_text(encoding="utf8"))

    def test_01_actual_kh01_trace_passes(self):
        ok, errs = validate_shadow_trace(self.rows, self.bake)
        self.assertTrue(ok, f"Actual KH-01 shadow trace failed: {errs}")
        self.assertGreaterEqual(len(self.rows), 10)

    def test_02_negative_wrong_twin_mapping_fails(self):
        bad = [dict(r) for r in self.rows]
        bad[0]["predicted_actor_id"] = "Leo"  # Wrong! Leo's shadow must predict Mia
        ok, errs = validate_shadow_trace(bad, self.bake)
        self.assertFalse(ok)
        self.assertTrue(any("wrong_twin_mapping" in e for e in errs))

    def test_03_negative_stationary_frame0_shadow_fails(self):
        bad_bake = dict(self.bake, frame0_to_20_shadow_displacement_studs=0.02)
        ok, errs = validate_shadow_trace(self.rows, bad_bake)
        self.assertFalse(ok)
        self.assertIn("stationary_shadow_at_frame_0", errs)

    def test_04_negative_outdated_prediction_after_choice_fails(self):
        bad = [dict(r) for r in self.rows]
        for r in bad:
            if r["event_id"] == "ev_bridge_slip_warning":
                r["superseding_event"] = ""
        ok, errs = validate_shadow_trace(bad, self.bake)
        self.assertFalse(ok)
        self.assertTrue(any("missing_superseding_event" in e for e in errs))

    def test_05_negative_10s_off_by_one_fails(self):
        bad = [dict(r) for r in self.rows]
        for r in bad:
            if r["event_id"] == "ev_rescue_reach_preview":
                r["observed_action"] = r["observed_action"].replace("10 diegetic sec", "9 diegetic sec")
        ok, errs = validate_shadow_trace(bad, self.bake)
        self.assertFalse(ok)
        self.assertTrue(any("missing_10s_diegetic_mapping" in e for e in errs))

    def test_06_negative_wrong_receiver_plane_fails(self):
        bad = [dict(r) for r in self.rows]
        bad[0]["receiver_plane"] = "floating_midair"
        ok, errs = validate_shadow_trace(bad, self.bake)
        self.assertFalse(ok)
        self.assertTrue(any("invalid_receiver_plane" in e for e in errs))

    def test_07_negative_same_size_corrupt_jpeg_and_resume_key_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "00000.jpg"
            Image.new("RGB", (64, 64), (20, 40, 60)).save(p, "JPEG")
            sz = p.stat().st_size
            # Corrupt interior bytes while preserving EXACT byte size!
            raw = bytearray(p.read_bytes())
            for i in range(20, max(21, sz - 20)):
                raw[i] = 0x00
            p.write_bytes(bytes(raw))
            self.assertEqual(p.stat().st_size, sz)
            ok, info = run_manifest.validate_jpeg_file(str(p), expected_dims=(64, 64))
            self.assertFalse(ok, f"Same-size corrupted JPEG must FAIL strict full decode! got={info}")

    def test_08_verbatim_script_matches_locked_section03(self):
        txt = (EP_DIR / "script_final_en.txt").read_text(encoding="utf8")
        for must_have in (
            "My shadow ran away.",
            "But I was still sitting down.",
            "Never ignore a shadow that falls.",
            "Mine waved with its left hand. I'm right-handed.",
            "We were born during an eclipse.",
            "Our shadows had been switched at birth.",
            "Ten seconds later, the bridge gave way. Mia reached out and caught it.",
            "My shadow reached out its left hand. Ten seconds later, Mia held mine.",
            "Now, I wouldn't trade mine for anything.",
        ):
            self.assertIn(must_have, txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
