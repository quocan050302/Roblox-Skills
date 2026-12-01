"""Deterministic Bounded Automatic Shot Repair Engine (HF1.A2).

When a planned world camera trajectory fails strict HF1.A1 camera truth on real evaluated
Blender frames (e.g. foreground actor arm/head filling the lens, roof/wall cutting across
the frustum, back-of-head facing camera on dialogue, or camera inside solid mesh), this module
searches a deterministic bounded set of story-preserving camera alternatives, evaluates them
directly against the live Blender depsgraph, selects the highest-scoring PASSING candidate,
and writes `SHOT_REPAIR_LOG.json`.

If NO candidate satisfies the shot-intent contract, the shot is explicitly flagged
`blocked_shot=True` (fail-closed in release QA — never silently falls back to a generic aerial).
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import camera_truth
from .world_camera import enforce_bvh_camera_clearance, plan_world_shot_trajectory


def _adaptive_shot_sample_frames(
    f0: int,
    f1_excl: int,
    eval_heads_for_shot: List[Dict[str, Any]],
) -> List[int]:
    """Select start, quartiles, mid, end, and worst inter-actor proximity frame inside a shot."""
    n = max(1, f1_excl - f0)
    if n <= 3:
        return list(range(f0, f0 + n))
    idxs = {0, n // 4, n // 2, (3 * n) // 4, n - 1}

    # Add closest inter-actor proximity frame when >=2 actors are active (catches pass-by arm/body occlusions!)
    best_i = None
    best_d = 1e9
    for i, hd in enumerate(eval_heads_for_shot):
        if len(hd) < 2:
            continue
        pts = [v[0] for v in hd.values()]
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                d = float((pts[a] - pts[b]).length)
                if d < best_d:
                    best_d = d
                    best_i = i
    if best_i is not None:
        idxs.add(best_i)
    return sorted(f0 + i for i in idxs if 0 <= i < n)


def _evaluate_trajectory_on_frames(
    sc: Any,
    cam: Any,
    world_rt: Any,
    shot: Dict[str, Any],
    shot_idx: int,
    f0: int,
    traj: Dict[str, Any],
    sample_frames: List[int],
    fps: int,
    cast: Dict[str, Any],
) -> Tuple[bool, float, List[Dict[str, Any]], List[str]]:
    """Evaluate a candidate trajectory on real Blender depsgraph frames using HF1.A1 camera truth."""
    import bpy
    from mathutils import Vector

    ox, oy, oz = world_rt.origin
    pos_arr = traj['positions']
    tgt_arr = traj['targets']
    lens = float(traj['lens'])
    rows: List[Dict[str, Any]] = []
    all_pass = True
    min_score = 1e9
    mean_score_acc = 0.0
    fail_reasons: List[str] = []

    for sf in sample_frames:
        lf = max(0, min(len(pos_arr) - 1, sf - f0))
        eye_w = (ox + float(pos_arr[lf, 0]), oy + float(pos_arr[lf, 1]), oz + float(pos_arr[lf, 2]))
        tgt_w = (ox + float(tgt_arr[lf, 0]), oy + float(tgt_arr[lf, 1]), oz + float(tgt_arr[lf, 2]))
        eye_safe, _ = enforce_bvh_camera_clearance(eye_w, tgt_w, world_rt.bvh)

        sc.frame_set(sf)
        cam.location = Vector(eye_safe)
        cam.rotation_euler = (Vector(tgt_w) - Vector(eye_safe)).to_track_quat('-Z', 'Y').to_euler()
        cam.data.lens = lens
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()

        row = camera_truth.evaluate_frame_truth(
            sc, dg, cam, shot, shot_idx, sf, fps, cast, bvh=world_rt.bvh,
        )
        rows.append(row)
        if not row['intent_pass']:
            all_pass = False
            fail_reasons.extend(row['fail_reasons'])
        sc_val = float(row['quality_score'])
        min_score = min(min_score, sc_val)
        mean_score_acc += sc_val

    mean_score = mean_score_acc / float(max(1, len(rows)))
    # Composite score heavily favors passing ALL frames + high minimum frame score
    composite = (1000.0 if all_pass else 0.0) + 0.65 * min_score + 0.35 * mean_score
    return all_pass, round(composite, 2), rows, sorted(set(fail_reasons))


def _build_repair_candidates(shot: Dict[str, Any], orig_rows: List[Dict[str, Any]]) -> List[Tuple[str, Dict[str, Any], float]]:
    """Generate deterministic bounded story-preserving candidate camera patches.

    Returns list of `(strategy_name, patched_shot_dict, intent_preservation_bonus)`.
    """
    wc_orig = dict(shot.get('world_cam') or {})
    mode = str(wc_orig.get('mode') or 'world_mcu')
    raw_intent, intent_grp = camera_truth.resolve_shot_intent(shot)
    orig_yaw = float(wc_orig.get('yaw', 26.0))
    orig_dist = float(wc_orig.get('dist', 5.4 if mode == 'world_cu' else 7.2))
    orig_lens = float(wc_orig.get('lens', 42.0 if intent_grp == 'dialogue_face' else 32.0))

    has_actor_blk = any(float(r.get('fg_actor_blocked_frac') or 0.0) > 0.05 for r in orig_rows)
    has_env_blk = any(float(r.get('fg_env_blocked_frac') or 0.0) > 0.05 or r.get('camera_inside_mesh') for r in orig_rows)
    has_back_face = any((r.get('facing_dot') is not None and float(r['facing_dot']) < 0.15) for r in orig_rows)

    cands: List[Tuple[str, Dict[str, Any], float]] = []

    def _patch(wc_updates: Dict[str, Any]) -> Dict[str, Any]:
        sh2 = copy.deepcopy(shot)
        wc2 = dict(sh2.get('world_cam') or {})
        # Remove rigid absolute endpoints only if we are switching to subject-relative repair
        if wc_updates.get('_clear_abs'):
            for k in ('eye_start', 'eye_end', 'target_start', 'target_end', 'offset', 'offset_start', 'offset_end'):
                wc2.pop(k, None)
        wc_clean = {k: v for k, v in wc_updates.items() if k != '_clear_abs'}
        wc2.update(wc_clean)
        # Preserve declared story intent explicitly!
        wc2.setdefault('intent', raw_intent)
        sh2['world_cam'] = wc2
        return sh2

    if intent_grp == 'establish_wide':
        # Wide/establish repair: lift & pull cleanly above roofs/obstructions while keeping same landmark target
        eye_a = wc_orig.get('eye_start')
        eye_b = wc_orig.get('eye_end')
        if eye_a is not None and eye_b is not None:
            cands.append(('lift_clear_4', _patch({
                'eye_start': [eye_a[0], eye_a[1], float(eye_a[2]) + 4.5],
                'eye_end': [eye_b[0], eye_b[1], float(eye_b[2]) + 4.5],
            }), 10.0))
            cands.append(('pull_lift_wide', _patch({
                'eye_start': [float(eye_a[0]) * 1.18, float(eye_a[1]) - 6.0, float(eye_a[2]) + 7.5],
                'eye_end': [float(eye_b[0]) * 1.18, float(eye_b[1]) - 6.0, float(eye_b[2]) + 7.5],
                'lens': max(22.0, orig_lens - 4.0),
            }), 6.0))
        else:
            cands.append(('elevated_clear_orbit', _patch({
                '_clear_abs': True, 'mode': 'aerial_establish', 'lens': 24.0, 'min_clearance': 4.5,
            }), 6.0))
        return cands

    # Portrait / dialogue / action-medium / tracking_back candidates
    # 1. Mirror side yaw (escaping blocking companion on near side or wall on one side)
    if mode in ('world_cu', 'world_mcu'):
        cands.append(('mirror_3q_side', _patch({
            'yaw': -orig_yaw, 'dist': max(orig_dist, 6.2), 'pitch_dz': 0.55,
        }), 14.0 if has_actor_blk else 10.0))
        cands.append(('pull_lift_front_3q', _patch({
            'yaw': 22.0 if orig_yaw >= 0 else -22.0,
            'dist': max(orig_dist * 1.28, 7.2),
            'pitch_dz': 0.85,
            'lens': min(orig_lens, 40.0),
        }), 11.0))
        cands.append(('opposite_clean_mcu', _patch({
            'mode': 'world_mcu',
            'yaw': -34.0 if orig_yaw >= 0 else 34.0,
            'dist': max(orig_dist * 1.35, 8.2),
            'pitch_dz': 1.15,
            'lens': 36.0,
        }), 8.0))
    else:
        # Offset-based modes (`bridge_track`, `reverse_angle`, `street_dolly`, `interior_walk`, `ots_dialogue`)
        if has_env_blk and wc_orig.get('offset') is not None:
            off = [float(v) for v in wc_orig['offset']]
            cands.append(('reverse_flip_clear_y', _patch({
                'offset': [-off[0] * 0.75, -abs(off[1]) * 0.78, max(2.4, off[2] + 0.6)],
                'lens': max(28.0, orig_lens),
            }), 13.0))
            cands.append(('reverse_lift_above_roof', _patch({
                'offset': [off[0] * 0.65, off[1] * 0.65, off[2] + 5.5],
                'lens': 28.0,
            }), 10.0))

        # Front 3/4 subject-facing hero medium (fixes back-facing dialogue, roof wall cuts, AND blue-arm near-lens blocks!)
        cands.append(('front_3q_right_clear', _patch({
            '_clear_abs': True,
            'mode': 'world_mcu',
            'yaw': 26.0,
            'dist': 7.6,
            'pitch_dz': 0.75,
            'lens': 36.0,
        }), 13.0 if (has_back_face or has_actor_blk) else 9.0))
        cands.append(('front_3q_left_clear', _patch({
            '_clear_abs': True,
            'mode': 'world_mcu',
            'yaw': -28.0,
            'dist': 7.8,
            'pitch_dz': 0.85,
            'lens': 36.0,
        }), 12.0 if (has_back_face or has_actor_blk) else 8.5))
        cands.append(('wide_clear_hero_pair', _patch({
            '_clear_abs': True,
            'mode': 'world_mcu',
            'yaw': 38.0 if not has_actor_blk else -42.0,
            'dist': 10.2,
            'pitch_dz': 1.85,
            'lens': 30.0,
        }), 7.5))

    # Universal high-clear last-resort (still subject-centered, never loses story subject!)
    cands.append(('elevated_subject_clear', _patch({
        '_clear_abs': True,
        'mode': 'world_mcu',
        'yaw': 18.0,
        'dist': 11.8,
        'pitch_dz': 3.4,
        'lens': 28.0,
    }), 3.0))
    return cands[:6]


def verify_and_repair_world_shot(
    sc: Any,
    cam: Any,
    world_rt: Any,
    shot_idx: int,
    shot: Dict[str, Any],
    f0: int,
    f1_excl: int,
    fps: int,
    eval_heads_for_shot: List[Dict[str, Any]],
    cast: Dict[str, Any],
    *,
    aspect: float = 9.0 / 16.0,
    seed: int = 42,
    enable_repair: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Plan a world shot trajectory, verify it on real Blender frames, and deterministically auto-repair if failing.

    Returns `(final_trajectory, repair_record)`.
    """
    ox, oy, oz = world_rt.origin
    shot_n = max(1, f1_excl - f0)

    def _head_fn(i: int, subj_nm: Optional[str]) -> Tuple[float, float, float]:
        hd = eval_heads_for_shot[min(i, len(eval_heads_for_shot) - 1)]
        if subj_nm and subj_nm in hd:
            hp = hd[subj_nm][0]
            return (float(hp.x - ox), float(hp.y - oy), float(hp.z - oz))
        if hd:
            hp = next(iter(hd.values()))[0]
            return (float(hp.x - ox), float(hp.y - oy), float(hp.z - oz))
        return (0.0, 0.0, world_rt.walkable_z(0.0, 0.0) + 4.5)

    orig_traj = plan_world_shot_trajectory(
        shot=shot,
        n_frames=shot_n,
        fps=fps,
        field=world_rt.field,
        surfaces=world_rt.surfaces,
        actor_heads_fn=_head_fn,
        aspect=aspect,
        seed=seed + shot_idx * 13,
    )

    sample_frames = _adaptive_shot_sample_frames(f0, f1_excl, eval_heads_for_shot)
    orig_pass, orig_score, orig_rows, orig_reasons = _evaluate_trajectory_on_frames(
        sc, cam, world_rt, shot, shot_idx, f0, orig_traj, sample_frames, fps, cast,
    )

    rec: Dict[str, Any] = {
        'shot_idx': int(shot_idx),
        'shot_intent': orig_traj.get('intent', orig_traj['mode']),
        'sample_frames': sample_frames,
        'original_pass': orig_pass,
        'original_score': orig_score,
        'original_fail_reasons': orig_reasons,
        'repaired': False,
        'selected_strategy': 'original',
        'blocked_shot': False,
        'final_pass': orig_pass,
        'final_score': orig_score,
        'final_fail_reasons': orig_reasons,
        'candidates_tried': [],
    }

    if orig_pass or not enable_repair:
        rec['blocked_shot'] = (not orig_pass)
        return orig_traj, rec

    candidates = _build_repair_candidates(shot, orig_rows)
    best_traj = orig_traj
    best_score = orig_score
    best_pass = False
    best_strat = 'original'
    best_reasons = orig_reasons

    # R3.R2.A3: Pre-plan all candidate trajectories, then flip evaluation loop to OUTER=frame, INNER=candidate!
    # Eliminates up to 7x redundant sc.frame_set(sf) calls while producing 100% IDENTICAL rows, scores & winner!
    import bpy
    from mathutils import Vector

    planned = []
    for strat_name, patched_shot, bonus in candidates:
        cand_traj = plan_world_shot_trajectory(
            shot=patched_shot,
            n_frames=shot_n,
            fps=fps,
            field=world_rt.field,
            surfaces=world_rt.surfaces,
            actor_heads_fn=_head_fn,
            aspect=aspect,
            seed=seed + shot_idx * 13,
        )
        planned.append((strat_name, patched_shot, bonus, cand_traj))

    cand_rows: List[List[Dict[str, Any]]] = [[] for _ in planned]
    ox, oy, oz = world_rt.origin
    for sf in sample_frames:
        sc.frame_set(sf)
        for ci, (_sn, patched_shot, _bon, cand_traj) in enumerate(planned):
            pos_arr = cand_traj['positions']
            tgt_arr = cand_traj['targets']
            lens = float(cand_traj['lens'])
            lf = max(0, min(len(pos_arr) - 1, sf - f0))
            eye_w = (ox + float(pos_arr[lf, 0]), oy + float(pos_arr[lf, 1]), oz + float(pos_arr[lf, 2]))
            tgt_w = (ox + float(tgt_arr[lf, 0]), oy + float(tgt_arr[lf, 1]), oz + float(tgt_arr[lf, 2]))
            eye_safe, _ = enforce_bvh_camera_clearance(eye_w, tgt_w, world_rt.bvh)
            cam.location = Vector(eye_safe)
            cam.rotation_euler = (Vector(tgt_w) - Vector(eye_safe)).to_track_quat('-Z', 'Y').to_euler()
            cam.data.lens = lens
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            row = camera_truth.evaluate_frame_truth(
                sc, dg, cam, patched_shot, shot_idx, sf, fps, cast, bvh=world_rt.bvh,
            )
            cand_rows[ci].append(row)

    for ci, (strat_name, _patched_shot, bonus, cand_traj) in enumerate(planned):
        rows_c = cand_rows[ci]
        c_pass = all(bool(r['intent_pass']) for r in rows_c)
        c_reasons = sorted(set(rr for r in rows_c if not r['intent_pass'] for rr in (r.get('fail_reasons') or [])))
        scores = [float(r['quality_score']) for r in rows_c]
        min_s = min(scores) if scores else 0.0
        mean_s = (sum(scores) / float(len(scores))) if scores else 0.0
        c_score = round((1000.0 if c_pass else 0.0) + 0.65 * min_s + 0.35 * mean_s, 2)
        eff_score = round(c_score + (bonus if c_pass else 0.0), 2)
        rec['candidates_tried'].append({
            'strategy': strat_name,
            'pass': c_pass,
            'score': c_score,
            'effective_score': eff_score,
            'fail_reasons': c_reasons,
        })
        if (c_pass and not best_pass) or (c_pass == best_pass and eff_score > best_score):
            best_traj = cand_traj
            best_score = eff_score
            best_pass = c_pass
            best_strat = strat_name
            best_reasons = c_reasons

    if best_pass:
        rec['repaired'] = True
        rec['selected_strategy'] = best_strat
        rec['final_pass'] = True
        rec['final_score'] = best_score
        rec['final_fail_reasons'] = []
        rec['blocked_shot'] = False
        best_traj['repaired'] = True
        best_traj['repair_strategy'] = best_strat
        return best_traj, rec

    # Fail closed: mark explicitly BLOCKED_SHOT (still choose least-bad trajectory for diagnostic inspection)
    rec['repaired'] = (best_strat != 'original')
    rec['selected_strategy'] = best_strat
    rec['final_pass'] = False
    rec['final_score'] = best_score
    rec['final_fail_reasons'] = best_reasons
    rec['blocked_shot'] = True
    best_traj['blocked_shot'] = True
    return best_traj, rec


def export_shot_repair_log_json(repair_records: List[Dict[str, Any]], out_path: Path) -> str:
    """Atomically write `SHOT_REPAIR_LOG.json` summarizing original vs repaired camera truth."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema_version': '1.0',
        'shots_evaluated': len(repair_records),
        'shots_repaired': sum(1 for r in repair_records if r.get('repaired')),
        'blocked_shots': [r['shot_idx'] for r in repair_records if r.get('blocked_shot')],
        'records': repair_records,
    }
    tmp = p.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(payload, indent=2), encoding='utf8')
    import os
    os.replace(tmp, p)
    return str(p)
