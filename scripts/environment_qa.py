#!/usr/bin/env python3
"""Strict Visual Truth & Release Environment Critic (R3.A9 / R3.R1.A7).

Explicit modes:
  - `preview`: compile/diagnostic sanity (allows absent full frame sequence, STILL fails closed on
    missing clash.txt/scene_metrics/WORLD_PLAN/WORLD_BUILD_REPORT, stale hashes, NaN, or corrupt images)
  - `draft`:   requires rendered frames/stills, semantic region masks (`WORLD_REGION_MASKS.json`),
    matched-camera causal event pairs (`EVENT_CAUSAL_PAIRS/`), real evaluated foot contact/slide,
    and camera truth (`SHOT_INTENT_COVERAGE.csv`)
  - `release`: full strict fail-closed release gate requiring complete frame sequence, all semantic
    region coverages, all causal event pairs with directional verification, zero clashes, zero node
    warnings, zero inside-mesh cameras, and verified contact/slide bounds

NEVER fabricates human visual approval: always emits `human_visual_review: "PENDING_HUMAN_REVIEW"`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kit.blox.world.world_schema import compute_world_plan_hash


REGION_PALETTE_RGB = [
    (22, 26, 34),     # 0 = sky / other
    (82, 186, 88),    # 1 = region 0 (e.g. summer / coral / street)
    (168, 218, 255),  # 2 = region 1 (e.g. winter / dome interior / market)
    (245, 178, 72),   # 3 = region 2
    (210, 118, 232),  # 4 = region 3
    (96, 224, 208),   # 5 = region 4
]


def _has_nonfinite(obj: Any) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_has_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_nonfinite(v) for v in obj)
    return False


def _load_rgb_strict(path: Path) -> Tuple[Optional[np.ndarray], Optional[str]]:
    if not path.is_file():
        return None, f'missing:{path.name}'
    if path.stat().st_size < 64:
        return None, f'truncated:{path.name}'
    try:
        with Image.open(path) as im:
            im.load()
            arr = np.asarray(im.convert('RGB'), dtype=np.float32) / 255.0
        if arr.ndim != 3 or arr.shape[0] < 16 or arr.shape[1] < 16:
            return None, f'invalid_dims:{path.name}'
        if not np.all(np.isfinite(arr)):
            return None, f'nonfinite_pixels:{path.name}'
        return arr, None
    except Exception as exc:
        return None, f'corrupt_image:{path.name}:{exc}'


def _frame_path(proj: Path, f: int, *, allow_stills: bool = True) -> Optional[Path]:
    subs = ('frames', 'stills') if allow_stills else ('frames',)
    for sub in subs:
        p = proj / sub / f'{int(f):05d}.jpg'
        if p.is_file():
            return p
    return None


def _analyze_frame_stats(arr: np.ndarray) -> Dict[str, float]:
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    warm_green = ((g > r * 1.05) & (g > b * 1.10) & (lum > 0.10)) | ((r > b * 1.25) & (g > b * 1.05) & (lum > 0.14))
    snow_cool = ((b >= r * 0.96) & (lum > 0.56)) | ((b > r * 1.12) & (b > g * 1.02) & (lum > 0.28))
    warm_glow = (r > 0.55) & (g > 0.35) & (r > b * 1.35)
    return {
        'mean_luma': round(float(lum.mean()), 4),
        'std_luma': round(float(lum.std()), 4),
        'mean_r': round(float(r.mean()), 4),
        'mean_g': round(float(g.mean()), 4),
        'mean_b': round(float(b.mean()), 4),
        'warm_green_frac': round(float(warm_green.mean()), 4),
        'snow_cool_frac': round(float(snow_cool.mean()), 4),
        'warm_glow_frac': round(float(warm_glow.mean()), 4),
        'dark_clip_frac': round(float((lum < 0.015).mean()), 4),
        'bright_clip_frac': round(float((lum > 0.985).mean()), 4),
    }


def _analyze_same_frame_biome_split(arr: np.ndarray) -> Dict[str, Any]:
    h, w, _ = arr.shape
    ground = arr[int(h * 0.35):, :, :]
    left = ground[:, : w // 2, :]
    right = ground[:, w // 2 :, :]
    sl = _analyze_frame_stats(left)
    sr = _analyze_frame_stats(right)
    left_warm_vs_right_cool = (sl['warm_green_frac'] >= 0.04) and (sr['snow_cool_frac'] >= 0.04)
    right_warm_vs_left_cool = (sr['warm_green_frac'] >= 0.04) and (sl['snow_cool_frac'] >= 0.04)
    color_contrast = abs((sl['mean_g'] - sl['mean_b']) - (sr['mean_g'] - sr['mean_b'])) + abs(sl['mean_luma'] - sr['mean_luma'])
    return {
        'left_stats': sl,
        'right_stats': sr,
        'both_biomes_visible_same_frame': bool(left_warm_vs_right_cool or right_warm_vs_left_cool),
        'half_color_contrast': round(float(color_contrast), 4),
    }


def _make_world_qa_sheet(proj: Path, frame_indices: List[int], labels: List[str], out_path: Path) -> Optional[str]:
    tiles = []
    for f, lbl in zip(frame_indices, labels):
        fp = _frame_path(proj, f)
        if fp is None:
            continue
        try:
            with Image.open(fp) as im:
                rgb = im.convert('RGB')
                tw = 270
                th = max(120, int(round(tw * rgb.height / max(1, rgb.width))))
                tile = rgb.resize((tw, th), Image.LANCZOS)
                dr = ImageDraw.Draw(tile)
                dr.rectangle((0, 0, tw, 22), fill=(10, 12, 18))
                dr.text((6, 4), f'f{f:04d} {lbl[:30]}', fill=(255, 224, 96))
                tiles.append(tile)
        except Exception:
            continue
    if not tiles:
        return None
    cols = min(4, len(tiles))
    rows = int(math.ceil(len(tiles) / cols))
    tw, th = tiles[0].size
    sheet = Image.new('RGB', (tw * cols, th * rows), (14, 16, 22))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * tw, (i // cols) * th))
    sheet.save(out_path, quality=92)
    return str(out_path)


def _render_region_mask_sheet(masks_payload: Dict[str, Any], out_path: Path) -> Optional[str]:
    """Render `REGION_MASK_SHEET.png` directly from evaluated 3D raycast semantic region grids."""
    samples = masks_payload.get('samples') or []
    region_ids = masks_payload.get('region_ids') or []
    if not samples:
        return None

    cell = 8
    tiles = []
    for s in samples[:8]:
        grid = s.get('mask_grid') or []
        if not grid:
            continue
        gh, gw = len(grid), len(grid[0])
        img = Image.new('RGB', (gw * cell, gh * cell + 46), (14, 16, 22))
        dr = ImageDraw.Draw(img)
        for iy in range(gh):
            for ix in range(gw):
                v = int(grid[iy][ix])
                col = REGION_PALETTE_RGB[v % len(REGION_PALETTE_RGB)]
                dr.rectangle((ix * cell, iy * cell + 24, (ix + 1) * cell - 1, (iy + 1) * cell + 23), fill=col)
        dr.rectangle((0, 0, gw * cell, 24), fill=(10, 12, 18))
        dr.text((4, 5), f"f{s.get('frame', 0):04d} S{s.get('shot_idx', 0)}", fill=(255, 224, 96))
        cov = s.get('region_coverage') or {}
        cov_txt = ' '.join(f'{k[:6]}:{int(round(float(v) * 100))}%' for k, v in list(cov.items())[:3])
        dr.text((4, gh * cell + 27), cov_txt[:34], fill=(220, 232, 245))
        tiles.append(img)

    if not tiles:
        return None
    cols = min(4, len(tiles))
    rows = int(math.ceil(len(tiles) / cols))
    tw, th = tiles[0].size
    legend_h = 34
    sheet = Image.new('RGB', (tw * cols, th * rows + legend_h), (12, 14, 20))
    dr_s = ImageDraw.Draw(sheet)
    x_cur = 8
    for idx, rid in enumerate(['sky/other'] + list(region_ids)):
        col = REGION_PALETTE_RGB[idx % len(REGION_PALETTE_RGB)]
        dr_s.rectangle((x_cur, 8, x_cur + 14, 22), fill=col)
        lbl = str(rid)[:16]
        dr_s.text((x_cur + 18, 9), lbl, fill=(235, 240, 248))
        x_cur += 24 + len(lbl) * 7
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * tw, legend_h + (i // cols) * th))
    sheet.save(out_path)
    return str(out_path)


def _check_causal_event_direction(ev_rec: Dict[str, Any]) -> Tuple[bool, str]:
    """Verify matched-camera causal event direction & visible magnitude (`post` vs `disabled` at exact same t & cam)."""
    act = str(ev_rec.get('action') or '')
    m = ev_rec.get('metrics') or {}
    st_post = ev_rec.get('state_post') or {}
    st_dis = ev_rec.get('state_disabled') or {}
    diff_cd = float(m.get('mean_abs_diff_post_vs_disabled', 0.0))
    luma_d = float(m.get('luma_delta_causal', 0.0))
    warm_d = float(m.get('warm_delta_causal', 0.0))
    white_d = float(m.get('white_delta_causal', 0.0))

    if diff_cd < 0.008:
        return False, f'insufficient_causal_pixel_delta({diff_cd:.5f} < 0.008)'

    if act in ('frost_advance', 'set_snow_cover'):
        if float(st_post.get('snow_cover_shift', 0.0)) <= float(st_dis.get('snow_cover_shift', 0.0)):
            return False, 'wrong_direction:snow_cover_shift_did_not_increase'
        if warm_d > 0.025:
            return False, f'wrong_direction:frost_made_frame_warmer(warm_delta={warm_d:.4f})'
        return True, f'causal_frost_ok(diff={diff_cd:.4f},white_d={white_d:+.4f},warm_d={warm_d:+.4f})'

    if act in ('bloom_wave', 'snow_melt'):
        if float(st_post.get('snow_cover_shift', 0.0)) >= float(st_dis.get('snow_cover_shift', 0.0)):
            return False, 'wrong_direction:snow_cover_shift_did_not_decrease'
        if act == 'bloom_wave' and warm_d < -0.02:
            return False, f'wrong_direction:bloom_made_frame_colder(warm_delta={warm_d:.4f})'
        return True, f'causal_bloom_ok(diff={diff_cd:.4f},warm_d={warm_d:+.4f})'

    if act == 'set_time_of_day':
        if float(st_post.get('sky_warmth', 0.0)) > float(st_dis.get('sky_warmth', 0.0)):
            if luma_d < 0.002 and warm_d < 0.002:
                return False, f'wrong_direction:dawn_did_not_brighten_or_warm(luma_d={luma_d:+.4f},warm_d={warm_d:+.4f})'
        return True, f'causal_tod_ok(diff={diff_cd:.4f},luma_d={luma_d:+.4f},warm_d={warm_d:+.4f})'

    if act == 'water_caustic_pulse':
        if float(st_post.get('caustic_strength', 0.0)) <= float(st_dis.get('caustic_strength', 0.0)):
            return False, 'wrong_direction:caustic_strength_did_not_increase'
        if luma_d < 0.001:
            return False, f'wrong_direction:caustic_pulse_did_not_brighten(luma_d={luma_d:+.4f})'
        return True, f'causal_caustic_ok(diff={diff_cd:.4f},luma_d={luma_d:+.4f})'

    if act == 'sunlight_shift':
        if luma_d < -0.02 and warm_d < -0.02:
            return False, f'wrong_direction:sunlight_shift_darkened_and_cooled(luma_d={luma_d:+.4f},warm_d={warm_d:+.4f})'
        return True, f'causal_sunlight_ok(diff={diff_cd:.4f},luma_d={luma_d:+.4f},warm_d={warm_d:+.4f})'

    return True, f'causal_generic_ok(diff={diff_cd:.4f})'


def _write_truth_matrix(rows: List[Dict[str, Any]], out_csv: Path) -> str:
    fields = ['gate_id', 'category', 'mode', 'status', 'measured', 'threshold', 'evidence_path', 'notes']
    with open(out_csv, 'w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})
    return str(out_csv)


def audit_world_project(
    project_dir: Path,
    out_json: Optional[Path] = None,
    out_sheet: Optional[Path] = None,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Run strict R3.R1 automated visual truth & technical world audit on a project directory."""
    proj = Path(project_dir).resolve()
    issues: List[str] = []
    warnings: List[str] = []
    repairs: List[str] = []
    matrix: List[Dict[str, Any]] = []

    def _rec(gate_id: str, cat: str, ok: bool, measured: Any, threshold: Any, ev_path: str = '', notes: str = '', warn_only: bool = False) -> None:
        status = 'PASS' if ok else ('WARN' if warn_only else 'FAIL')
        matrix.append({
            'gate_id': gate_id,
            'category': cat,
            'mode': eff_mode,
            'status': status,
            'measured': str(measured),
            'threshold': str(threshold),
            'evidence_path': ev_path,
            'notes': notes,
        })
        if not ok:
            msg = f'[{gate_id}] {notes or f"measured={measured} vs threshold={threshold}"}'
            if warn_only:
                warnings.append(msg)
            else:
                issues.append(msg)

    # Discover available rendered frames first so auto-mode can tell compile-only preview vs rendered draft
    avail_frames: List[int] = []
    frame_sub_counts = {'frames': 0, 'stills': 0}
    for sub in ('frames', 'stills'):
        dsub = proj / sub
        if dsub.is_dir():
            for p in sorted(dsub.glob('*.jpg')):
                if p.stem.isdigit():
                    avail_frames.append(int(p.stem))
                    frame_sub_counts[sub] += 1
    avail_frames = sorted(set(avail_frames))

    if mode is None:
        eff_mode = 'draft' if avail_frames else 'preview'
    else:
        eff_mode = str(mode).strip().lower()
        if eff_mode not in ('preview', 'draft', 'release'):
            raise ValueError(f'Unknown QA mode {mode!r}; expected preview, draft, or release')
    strict_visual = eff_mode in ('draft', 'release')

    # Load core artifacts (fail closed if missing or corrupt JSON!)
    def _load_json_checked(p: Path, label: str, required: bool = True) -> Tuple[Any, bool]:
        if not p.is_file():
            if required:
                _rec(f'file_{label}', 'integrity', False, 'missing', 'present', str(p), f'Missing required artifact {p.name}')
            return None, False
        try:
            obj = json.loads(p.read_text(encoding='utf8'))
        except Exception as exc:
            _rec(f'file_{label}', 'integrity', False, 'corrupt_json', 'valid_json', str(p), f'Corrupt JSON in {p.name}: {exc}')
            return None, False
        if _has_nonfinite(obj):
            _rec(f'finite_{label}', 'integrity', False, 'NaN/Inf', 'all_finite', str(p), f'Non-finite numeric value in {p.name}')
            return obj, False
        _rec(f'file_{label}', 'integrity', True, 'ok', 'valid_finite_json', str(p))
        return obj, True

    spec, _ = _load_json_checked(proj / 'timed.json', 'timed_json', required=True)
    spec = spec if isinstance(spec, dict) else {}
    wspec = spec.get('world') or {}
    plan, _ = _load_json_checked(proj / 'WORLD_PLAN.json', 'world_plan', required=True)
    plan = plan if isinstance(plan, dict) else {}
    build, _ = _load_json_checked(proj / 'WORLD_BUILD_REPORT.json', 'world_build_report', required=True)
    build = build if isinstance(build, dict) else {}
    cam_trace, _ = _load_json_checked(proj / 'WORLD_CAMERA_TRACE.json', 'world_camera_trace', required=any(s.get('world_cam') for s in (spec.get('shots') or [])))
    cam_trace = cam_trace if isinstance(cam_trace, list) else []
    metrics, _ = _load_json_checked(proj / 'scene_metrics.json', 'scene_metrics', required=True)
    metrics = metrics if isinstance(metrics, dict) else {}
    region_masks, _ = _load_json_checked(proj / 'WORLD_REGION_MASKS.json', 'world_region_masks', required=strict_visual)
    region_masks = region_masks if isinstance(region_masks, dict) else {}

    fps = int(spec.get('fps', 30))
    n_frames = int(metrics.get('frames') or math.ceil(float(spec.get('dur', 15.0)) * fps))

    # 1. Cross-Artifact Hash Freshness & Provenance Integrity (stale-artifact negative control!)
    expected_plan_sha = compute_world_plan_hash(wspec) if wspec else ''
    hash_mismatches = []
    for lbl, obj in (
        ('WORLD_PLAN.json', plan),
        ('WORLD_BUILD_REPORT.json', build),
        ('scene_metrics.json', metrics),
        ('WORLD_REGION_MASKS.json', region_masks),
    ):
        if obj and obj.get('world_plan_sha256'):
            if str(obj['world_plan_sha256']) != expected_plan_sha:
                hash_mismatches.append(f'{lbl}:{str(obj["world_plan_sha256"])[:12]}!={expected_plan_sha[:12]}')
        elif obj and lbl in ('WORLD_PLAN.json', 'WORLD_BUILD_REPORT.json') and expected_plan_sha:
            hash_mismatches.append(f'{lbl}:missing_hash')
    _rec(
        'plan_hash_consistency', 'integrity', len(hash_mismatches) == 0,
        'matched' if not hash_mismatches else ';'.join(hash_mismatches),
        f'=={expected_plan_sha[:12]}',
        str(proj / 'WORLD_PLAN.json'),
        f'Stale or mismatched world_plan_sha256 across artifacts: {hash_mismatches}' if hash_mismatches else 'All artifacts match current timed.json world hash',
    )

    # 2. Geometry / Node Validation / Instancing
    if build:
        lint_errs = build.get('node_lint_issues') or []
        mod_warns = (build.get('node_validation') or {}).get('modifier_warnings') or []
        _rec('node_lint_zero', 'geometry', len(lint_errs) == 0, len(lint_errs), '0', str(proj / 'WORLD_BUILD_REPORT.json'), str(lint_errs[:3]) if lint_errs else '')
        _rec('node_modifier_warnings_zero', 'geometry', len(mod_warns) == 0, len(mod_warns), '0', str(proj / 'WORLD_BUILD_REPORT.json'), str(mod_warns[:3]) if mod_warns else '')
        tv = int(build.get('terrain_verts', 0))
        _rec('terrain_verts_min', 'geometry', tv >= 64, tv, '>=64', str(proj / 'WORLD_BUILD_REPORT.json'))
        veg = build.get('vegetation') or {}
        if veg.get('enabled'):
            _rec('vegetation_instanced_only', 'geometry', bool(veg.get('instanced_only')), veg.get('instanced_only'), 'True', str(proj / 'WORLD_BUILD_REPORT.json'))

    # 3. Clash Gate (FAIL CLOSED if clash.txt missing!)
    clash_p = proj / 'clash.txt'
    if not clash_p.is_file():
        clash_lines: List[str] = []
        _rec('clash_file_present', 'contact', False, 'missing', 'present', str(clash_p), 'Missing required clash.txt (cannot assume zero clashes!)')
    else:
        clash_lines = [ln.strip() for ln in clash_p.read_text(encoding='utf8').splitlines() if ln.strip()]
        _rec('actor_clash_zero', 'contact', len(clash_lines) == 0, len(clash_lines), '0', str(clash_p), f'Actor mesh clash count = {len(clash_lines)}' if clash_lines else '')

    # 4. Real Evaluated Foot Contact & Foot-Slide Audit
    has_actors = any(bool(s.get('actors')) for s in (spec.get('shots') or []))
    foot_errors: List[float] = []
    worst_contact: Optional[Dict[str, Any]] = None
    non_eval_sources = 0
    for row in metrics.get('samples') or []:
        for anm, ainfo in (row.get('actors') or {}).items():
            if ainfo.get('seated'):
                continue
            if 'foot_contact_error_z' in ainfo and ainfo['foot_contact_error_z'] is not None:
                err = float(ainfo['foot_contact_error_z'])
                if not math.isfinite(err):
                    _rec('foot_error_finite', 'contact', False, 'NaN', 'finite', str(proj / 'scene_metrics.json'), f'Non-finite foot_contact_error_z at frame {row["frame"]}')
                    continue
                foot_errors.append(err)
                if ainfo.get('sole_source') and ainfo.get('sole_source') not in ('evaluated_foot_mesh', 'evaluated_foot_bone'):
                    non_eval_sources += 1
                if worst_contact is None or err > worst_contact['error_z']:
                    worst_contact = {'frame': row['frame'], 'actor': anm, 'error_z': round(err, 4), 'sole_source': ainfo.get('sole_source')}

    if has_actors:
        _rec('foot_samples_present', 'contact', len(foot_errors) > 0, len(foot_errors), '>0', str(proj / 'scene_metrics.json'), 'Missing foot contact samples for active actors' if not foot_errors else '')
    max_foot_err = max(foot_errors) if foot_errors else None
    if max_foot_err is not None:
        _rec(
            'foot_contact_sole_err', 'contact', max_foot_err <= 0.22,
            round(max_foot_err, 4), '<=0.22 studs', str(proj / 'CONTACT_TRACE.csv'),
            f'Actor sole contact error {max_foot_err:.4f} studs > 0.22 ({worst_contact})' if max_foot_err > 0.22 else '',
        )
    if strict_visual and has_actors:
        _rec('foot_sole_independent_eval', 'contact', non_eval_sources == 0, non_eval_sources, '0 non-evaluated', str(proj / 'CONTACT_TRACE.csv'))

    # Foot-slide check from CONTACT_TRACE.csv / contact_summary
    contact_csv = proj / 'CONTACT_TRACE.csv'
    max_slide_rate = 0.0
    stationary_slide_violations = 0
    if contact_csv.is_file():
        try:
            walk_rates: List[float] = []
            with open(contact_csv, encoding='utf8', newline='') as fh:
                for row in csv.DictReader(fh):
                    sr = float(row.get('foot_slide_rate') or 0.0)
                    max_slide_rate = max(max_slide_rate, sr)
                    anim = str(row.get('anim') or '')
                    is_seated = str(row.get('seated') or '').lower() == 'true'
                    is_loco = any(k in anim for k in ('walk', 'run'))
                    if (not is_seated) and (not is_loco) and sr > 1.25:
                        stationary_slide_violations += 1
                    elif is_loco and sr > 0.0:
                        walk_rates.append(sr)
            med_walk_rate = float(np.median(walk_rates)) if walk_rates else 0.0
            _rec(
                'foot_slide_audit', 'contact',
                (stationary_slide_violations == 0 and med_walk_rate <= 9.5 and max_slide_rate <= 16.0),
                f'max_rate={max_slide_rate:.2f},med_walk={med_walk_rate:.2f},stat_viol={stationary_slide_violations}',
                'stat_viol==0 & med_walk<=9.5 & max_rate<=16.0',
                str(contact_csv),
                'Planted foot sliding/skating detected!' if (stationary_slide_violations > 0 or med_walk_rate > 9.5 or max_slide_rate > 16.0) else '',
            )
        except Exception as exc:
            _rec('foot_slide_csv_valid', 'contact', False, 'corrupt', 'valid_csv', str(contact_csv), str(exc))
    elif strict_visual and has_actors:
        _rec('contact_trace_csv_present', 'contact', False, 'missing', 'present', str(contact_csv), 'Missing CONTACT_TRACE.csv')

    # 5. Camera Trace & Strict HF1.A1/A2/A8 Camera Truth Checks (inside-mesh, actor/env fg blockage, hair, intent, blocked shots)
    bvh_adj_count = sum(1 for row in cam_trace if row.get('bvh_adjusted'))
    if any(s.get('world_cam') for s in (spec.get('shots') or [])):
        _rec('camera_trace_present', 'camera', len(cam_trace) > 0, len(cam_trace), '>0', str(proj / 'WORLD_CAMERA_TRACE.json'))
    ct_sum = build.get('camera_truth_summary') or {}
    if ct_sum:
        _rec('camera_never_inside_mesh', 'camera', not bool(ct_sum.get('any_inside_mesh')), ct_sum.get('any_inside_mesh'), 'False', str(proj / 'SHOT_INTENT_COVERAGE.csv'))
        _rec('camera_never_behind_subject', 'camera', not bool(ct_sum.get('any_behind_camera', False)), ct_sum.get('any_behind_camera', False), 'False', str(proj / 'SHOT_INTENT_COVERAGE.csv'))
        fg_blk = float(ct_sum.get('max_fg_blocked_frac', 0.0))
        fg_thr = 0.15 if strict_visual else 0.25
        _rec(
            'camera_fg_clearance', 'camera', fg_blk <= fg_thr, fg_blk, f'<={fg_thr}', str(proj / 'SHOT_INTENT_COVERAGE.csv'),
            f'Unapproved foreground blockage {fg_blk:.3f} > {fg_thr} (actor={ct_sum.get("max_fg_actor_blocked_frac")}, env={ct_sum.get("max_fg_env_blocked_frac")})' if fg_blk > fg_thr else '',
        )
        hair_fail = bool(ct_sum.get('any_dialogue_hair_occluded')) or (eff_mode == 'release' and bool(ct_sum.get('any_hair_occluded')))
        if hair_fail:
            _rec('camera_eyes_hair_clear', 'camera', False, 'hair_occluded', 'False', str(proj / 'SHOT_INTENT_COVERAGE.csv'), 'Own hair occluded eyes on a sampled dialogue/release frame')
        elif ct_sum.get('any_hair_occluded'):
            _rec('camera_eyes_hair_clear', 'camera', False, 'hair_occluded', 'False', str(proj / 'SHOT_INTENT_COVERAGE.csv'), 'Own hair occluded eyes on a non-dialogue frame', warn_only=True)
        if 'all_intent_pass' in ct_sum and strict_visual:
            _rec(
                'camera_intent_all_pass', 'camera', bool(ct_sum.get('all_intent_pass', True)),
                f"failed_samples={ct_sum.get('failed_samples', 0)}", 'failed_samples==0',
                str(proj / 'CAMERA_TRUTH_FRAME_TRACE.csv'),
                'One or more shots violated their HF1 shot-intent camera contract!' if not ct_sum.get('all_intent_pass', True) else '',
            )
    sr_sum = build.get('shot_repair_summary') or {}
    blocked_list = sr_sum.get('blocked_shots') or []
    if sr_sum and strict_visual:
        _rec(
            'shot_repair_zero_blocked', 'camera', len(blocked_list) == 0,
            blocked_list, '[]', str(proj / 'SHOT_REPAIR_LOG.json'),
            f'Unrepairable BLOCKED_SHOT(s): {blocked_list}' if blocked_list else '',
        )

    cov_csv = proj / 'SHOT_INTENT_COVERAGE.csv'
    if strict_visual:
        if not cov_csv.is_file():
            _rec('shot_intent_coverage_csv', 'camera', False, 'missing', 'present', str(cov_csv), 'Missing SHOT_INTENT_COVERAGE.csv')
        else:
            try:
                with open(cov_csv, encoding='utf8', newline='') as fh:
                    cov_rows = list(csv.DictReader(fh))
                if not cov_rows:
                    _rec('shot_intent_coverage_csv', 'camera', False, 'empty_rows', '>=1 row', str(cov_csv), 'SHOT_INTENT_COVERAGE.csv has 0 rows')
                else:
                    bad_shots = [
                        r.get('shot_idx') for r in cov_rows
                        if str(r.get('blocked_shot', '')).lower() == 'true' or str(r.get('all_frames_pass', '')).lower() == 'false'
                    ]
                    _rec(
                        'shot_intent_coverage_rows_pass', 'camera', len(bad_shots) == 0,
                        f'rows={len(cov_rows)},bad={bad_shots}', 'bad==[]', str(cov_csv),
                        f'Failing/blocked shots in SHOT_INTENT_COVERAGE.csv: {bad_shots}' if bad_shots else '',
                    )
            except Exception as exc:
                _rec('shot_intent_coverage_csv', 'camera', False, 'corrupt', 'valid_csv', str(cov_csv), str(exc))

    # 6. Rendered Frame Integrity & Exposure Audit (EXACT N frames in release mode — ZERO n_frames-2 slack!)
    shots = spec.get('shots') or []
    sample_f_list: List[int] = []
    sample_labels: List[str] = []
    for si, s in enumerate(shots):
        f_mid = min(max(0, n_frames - 1), int(round(((float(s['t0']) + float(s['t1'])) * 0.5) * fps)))
        sample_f_list.append(f_mid)
        wc_m = (s.get('world_cam') or {}).get('mode') or s.get('cam', 'cam')
        sample_labels.append(f'S{si}:{wc_m}')

    exposure_audit: Dict[str, Any] = {'checked_frames': 0, 'black_frames': 0, 'blown_frames': 0, 'corrupt_frames': 0, 'flat_frames': 0}
    biome_pixel_audit: Dict[str, Any] = {'evaluated': False}
    event_pixel_audit: Dict[str, Any] = {'evaluated': False, 'events': []}

    if eff_mode == 'release':
        frames_dir_p = proj / 'frames'
        actual_set = {int(p.stem) for p in frames_dir_p.glob('*.jpg') if p.stem.isdigit()} if frames_dir_p.is_dir() else set()
        expected_set = set(range(n_frames))
        missing_idx = sorted(expected_set - actual_set)
        extra_idx = sorted(actual_set - expected_set)
        exact_ok = (len(missing_idx) == 0 and len(extra_idx) == 0 and len(actual_set) == n_frames)
        _rec(
            'release_frames_complete', 'render',
            exact_ok,
            f"{len(actual_set)}/{n_frames} (missing={len(missing_idx)},extra={len(extra_idx)})", f'exact=={n_frames}',
            str(frames_dir_p),
            f'Release mode requires exact {n_frames} frames 0..{n_frames - 1} (missing={missing_idx[:5]}, extra={extra_idx[:5]})' if not exact_ok else '',
        )
    elif eff_mode == 'draft':
        _rec(
            'draft_frames_present', 'render', len(avail_frames) > 0, len(avail_frames), '>0',
            str(proj / 'frames'), 'Draft mode requires rendered frames or stills' if not avail_frames else '',
        )

    allow_stills_fb = (eff_mode != 'release')
    if avail_frames:
        check_fs = [f for f in sample_f_list if _frame_path(proj, f, allow_stills=allow_stills_fb) is not None]
        if not check_fs:
            step = max(1, len(avail_frames) // 8)
            check_fs = avail_frames[::step][:8]
        for cf in check_fs:
            fp = _frame_path(proj, cf, allow_stills=allow_stills_fb)
            arr, img_err = _load_rgb_strict(fp) if fp is not None else (None, 'missing')
            if img_err or arr is None:
                exposure_audit['corrupt_frames'] += 1
                continue
            st = _analyze_frame_stats(arr)
            exposure_audit['checked_frames'] += 1
            if st['mean_luma'] < 0.025:
                exposure_audit['black_frames'] += 1
            if st['std_luma'] < 0.008:
                exposure_audit['flat_frames'] += 1
            if st['bright_clip_frac'] > 0.65:
                exposure_audit['blown_frames'] += 1

        _rec('frames_decode_clean', 'render', exposure_audit['corrupt_frames'] == 0, exposure_audit['corrupt_frames'], '0', str(proj / 'frames'), 'Corrupt or truncated JPEG frames detected!' if exposure_audit['corrupt_frames'] else '')
        _rec('frames_not_black', 'render', exposure_audit['black_frames'] == 0, exposure_audit['black_frames'], '0', str(proj / 'frames'), 'Black frames detected (mean_luma < 0.025)' if exposure_audit['black_frames'] else '')
        _rec('frames_not_flat', 'render', exposure_audit['flat_frames'] == 0, exposure_audit['flat_frames'], '0', str(proj / 'frames'), 'Flat zero-variance frames detected' if exposure_audit['flat_frames'] else '')
        if exposure_audit['blown_frames'] > 0:
            _rec('frames_highlight_clip', 'render', False, exposure_audit['blown_frames'], '0', str(proj / 'frames'), 'Overexposed frames >65% bright clip', warn_only=True)

        # Supplementary pixel split check on establishing frame
        est_f = check_fs[0]
        est_fp = _frame_path(proj, est_f, allow_stills=allow_stills_fb)
        est_arr, _ = _load_rgb_strict(est_fp) if est_fp is not None else (None, 'missing')
        if est_arr is not None:
            biome_pixel_audit = {'evaluated': True, 'frame': est_f, **_analyze_same_frame_biome_split(est_arr)}

    # 7. Semantic Region ID Projection & Visibility Truth (DEFEATS fake-color-light spoofing!)
    rse = wspec.get('required_semantic_evidence') or {}
    req_regions = list(rse.get('region_ids') or [str(r.get('id')) for r in (wspec.get('regions') or []) if isinstance(r, dict) and r.get('id')])
    region_mask_sheet_path = None
    semantic_region_audit: Dict[str, Any] = {'evaluated': False, 'required_regions': req_regions, 'max_coverage': {}, 'same_frame_multi_region': False}

    if region_masks and (region_masks.get('samples') or []):
        samples_rm = region_masks['samples']
        max_cov: Dict[str, float] = {}
        same_frame_multi = False
        for sm in samples_rm:
            rc = sm.get('region_coverage') or {}
            vis_here = 0
            for rid, frac in rc.items():
                fv = float(frac)
                max_cov[rid] = max(max_cov.get(rid, 0.0), fv)
                if fv >= 0.035:
                    vis_here += 1
            if vis_here >= 2:
                same_frame_multi = True
        semantic_region_audit = {
            'evaluated': True,
            'required_regions': req_regions,
            'present_region_ids': region_masks.get('region_ids', []),
            'max_coverage': {k: round(v, 4) for k, v in max_cov.items()},
            'same_frame_multi_region': same_frame_multi,
        }
        region_mask_sheet_path = _render_region_mask_sheet(region_masks, proj / 'REGION_MASK_SHEET.png')

        if strict_visual and req_regions:
            min_cov_thr = 0.035
            missing_regs = [rid for rid in req_regions if max_cov.get(rid, 0.0) < min_cov_thr]
            _rec(
                'semantic_region_coverage', 'visual_truth', len(missing_regs) == 0,
                {rid: round(max_cov.get(rid, 0.0), 4) for rid in req_regions},
                f'all>={min_cov_thr}',
                str(proj / 'WORLD_REGION_MASKS.json'),
                f'Required semantic regions not truly visible in evaluated 3D projection: {missing_regs}' if missing_regs else 'All required regions verified in 3D semantic raycast projection',
            )
            if len(req_regions) >= 2 and wspec.get('layout') in ('two_biome_valley', 'floating_islands', 'underwater_habitat'):
                _rec(
                    'same_frame_dual_region_truth', 'visual_truth', same_frame_multi,
                    same_frame_multi, 'True', str(proj / 'REGION_MASK_SHEET.png'),
                    'Multi-region world never showed >=2 real semantic regions simultaneously in one camera view!' if not same_frame_multi else '',
                )
    elif strict_visual and req_regions:
        _rec('semantic_region_masks_missing', 'visual_truth', False, 'missing', 'WORLD_REGION_MASKS.json', str(proj / 'WORLD_REGION_MASKS.json'), 'Missing semantic region masks in draft/release mode')

    # 8. Matched-Camera Causal Event Controls (DEFEATS camera-cut-only spoofing & missing-2nd-event!)
    req_events = list(rse.get('event_ids') or [str(e.get('id')) for e in (wspec.get('world_events') or []) if isinstance(e, dict) and e.get('id')])
    causal_dir = proj / 'EVENT_CAUSAL_PAIRS'
    causal_man_p = causal_dir / 'manifest.json'
    if req_events and strict_visual:
        cman, cman_ok = _load_json_checked(causal_man_p, 'causal_events_manifest', required=True)
        if cman_ok and isinstance(cman, dict):
            if expected_plan_sha and str(cman.get('world_plan_sha256') or '') != expected_plan_sha:
                _rec('causal_manifest_fresh', 'visual_truth', False, str(cman.get('world_plan_sha256'))[:12], expected_plan_sha[:12], str(causal_man_p), 'Stale EVENT_CAUSAL_PAIRS/manifest.json hash mismatch!')
            by_id = {str(ev.get('id')): ev for ev in (cman.get('events') or []) if isinstance(ev, dict)}
            ev_audits = []
            for eid in req_events:
                rec = by_id.get(eid)
                if rec is None:
                    _rec(f'causal_event_{eid}', 'visual_truth', False, 'missing', 'verified_pair', str(causal_man_p), f'Required world event {eid!r} missing from EVENT_CAUSAL_PAIRS/manifest.json')
                    continue
                files_d = rec.get('files') or {}
                # Verify all 3 diagnostic JPEGs exist and decode cleanly AND recompute post vs disabled diff directly from pixels!
                arr_pre, err_pre = _load_rgb_strict(causal_dir / str(files_d.get('pre', '')))
                arr_post, err_post = _load_rgb_strict(causal_dir / str(files_d.get('post', '')))
                arr_dis, err_dis = _load_rgb_strict(causal_dir / str(files_d.get('disabled', '')))
                if err_pre or err_post or err_dis or arr_pre is None or arr_post is None or arr_dis is None:
                    _rec(f'causal_event_{eid}_files', 'visual_truth', False, f'{err_pre}|{err_post}|{err_dis}', '3 valid JPEGs', str(causal_dir), f'Missing/corrupt causal pair images for {eid}')
                    continue
                # Independently verify pixel delta from actual JPEGs (cannot spoof manifest numbers!)
                real_diff_pd = float(np.mean(np.abs(arr_post - arr_dis)))
                st_post_px = _analyze_frame_stats(arr_post)
                st_dis_px = _analyze_frame_stats(arr_dis)
                rec_checked = dict(rec)
                rec_checked['metrics'] = dict(rec.get('metrics') or {})
                rec_checked['metrics']['mean_abs_diff_post_vs_disabled'] = round(real_diff_pd, 5)
                rec_checked['metrics']['luma_delta_causal'] = round(st_post_px['mean_luma'] - st_dis_px['mean_luma'], 5)
                rec_checked['metrics']['warm_delta_causal'] = round((st_post_px['mean_r'] - st_post_px['mean_b']) - (st_dis_px['mean_r'] - st_dis_px['mean_b']), 5)
                ok_ev, note_ev = _check_causal_event_direction(rec_checked)
                _rec(
                    f'causal_event_{eid}', 'visual_truth', ok_ev,
                    f"diff_pd={real_diff_pd:.4f},luma_d={rec_checked['metrics']['luma_delta_causal']:+.4f},warm_d={rec_checked['metrics']['warm_delta_causal']:+.4f}",
                    'diff_pd>=0.008 & direction_ok',
                    str(causal_dir / str(files_d.get('post', ''))),
                    note_ev,
                )
                ev_audits.append({'id': eid, 'ok': ok_ev, 'note': note_ev, 'metrics': rec_checked['metrics']})
            event_pixel_audit = {'evaluated': True, 'method': 'fixed_camera_matched_causal_pairs', 'events': ev_audits}

        # HF1.A6 Final-Frame World-Event State Persistence Gate
        wevs = sorted(list(wspec.get('world_events') or []), key=lambda e: float(e.get('t0', e.get('t', 0.0))))
        if wevs and build.get('final_world_state'):
            last_ev = wevs[-1]
            last_act = str(last_ev.get('action') or '')
            fst = build['final_world_state']
            if last_act in ('bloom_wave', 'snow_melt'):
                tp = float(fst.get('thaw_progress', 0.0))
                rs = float(fst.get('roof_snow_cover', 1.0))
                thaw_ok = (tp >= 0.70 and rs <= 0.30)
                _rec(
                    'world_event_final_thaw_persists', 'continuity', thaw_ok,
                    f'thaw={tp:.2f},roof_snow={rs:.2f}', 'thaw>=0.70 & roof_snow<=0.30',
                    str(proj / 'WORLD_EVENT_TRACE.csv'),
                    f'Final-frame thaw state did not persist cleanly after {last_act}!' if not thaw_ok else '',
                )
            elif last_act == 'frost_advance':
                sc_s = float(fst.get('snow_cover_shift', 0.0))
                _rec(
                    'world_event_final_frost_persists', 'continuity', sc_s >= 0.40,
                    f'snow_cover_shift={sc_s:.2f}', '>=0.40',
                    str(proj / 'WORLD_EVENT_TRACE.csv'),
                    'Final-frame frost state did not persist!' if sc_s < 0.40 else '',
                )

    sheet_out = out_sheet or (proj / 'WORLD_QA_SHEET.jpg')
    sheet_path = _make_world_qa_sheet(proj, sample_f_list[:12], sample_labels[:12], sheet_out)
    matrix_path = _write_truth_matrix(matrix, proj / 'VISUAL_TRUTH_MATRIX.csv')

    result = {
        'schema_version': '1.1',
        'mode': eff_mode,
        'project': str(proj),
        'world_id': wspec.get('world_id') or build.get('world_id'),
        'layout': wspec.get('layout') or build.get('layout'),
        'world_plan_sha256': expected_plan_sha or plan.get('world_plan_sha256') or build.get('world_plan_sha256'),
        'technical_ok': len(issues) == 0,
        'human_visual_review': 'PENDING_HUMAN_REVIEW',
        'issues': issues,
        'warnings': warnings,
        'repair_recommendations': repairs,
        'geometry_audit': {
            'terrain_verts': build.get('terrain_verts'),
            'terrain_faces': build.get('terrain_faces'),
            'node_lint_issues': build.get('node_lint_issues', []),
            'node_modifier_warnings': (build.get('node_validation') or {}).get('modifier_warnings', []),
            'node_group_hashes': build.get('node_group_hashes', {}),
            'vegetation_instanced_only': (build.get('vegetation') or {}).get('instanced_only'),
            'upstream_terrain_used': (build.get('terrain_upstream') or {}).get('used'),
        },
        'contact_audit': {
            'samples_checked': len(foot_errors),
            'max_foot_contact_error_z': round(max_foot_err, 4) if max_foot_err is not None else None,
            'worst_contact': worst_contact,
            'max_foot_slide_rate': round(max_slide_rate, 4),
            'stationary_slide_violations': stationary_slide_violations,
            'clash_count': len(clash_lines),
        },
        'camera_audit': {
            'trace_samples': len(cam_trace),
            'bvh_adjusted_count': bvh_adj_count,
            'camera_truth_summary': ct_sum,
        },
        'exposure_audit': exposure_audit,
        'semantic_region_audit': semantic_region_audit,
        'biome_pixel_audit': biome_pixel_audit,
        'event_pixel_audit': event_pixel_audit,
        'world_qa_sheet': sheet_path,
        'region_mask_sheet': region_mask_sheet_path,
        'visual_truth_matrix_csv': matrix_path,
    }

    dst_r1 = proj / 'ENVIRONMENT_QA_REPORT.json'
    dst_r1.write_text(json.dumps(result, indent=2), encoding='utf8')
    dst = out_json or (proj / 'environment_qa.json')
    if dst.resolve() != dst_r1.resolve():
        dst.write_text(json.dumps(result, indent=2), encoding='utf8')
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description='Run R3.R1 strict automated technical & visual truth QA on a world project')
    ap.add_argument('project_dir', help='Compiled/rendered project directory')
    ap.add_argument('--mode', choices=['preview', 'draft', 'release'], default=None, help='QA strictness mode')
    ap.add_argument('--json-out', default=None, help='Output path for environment_qa.json')
    ap.add_argument('--sheet-out', default=None, help='Output path for WORLD_QA_SHEET.jpg')
    args = ap.parse_args(argv)
    res = audit_world_project(
        Path(args.project_dir),
        out_json=Path(args.json_out) if args.json_out else None,
        out_sheet=Path(args.sheet_out) if args.sheet_out else None,
        mode=args.mode,
    )
    print(
        f"[environment_qa] mode={res['mode']} world={res['world_id']} technical_ok={res['technical_ok']} "
        f"human_review={res['human_visual_review']} issues={len(res['issues'])} "
        f"warnings={len(res['warnings'])} max_foot_err={res['contact_audit']['max_foot_contact_error_z']}"
    )
    if not res['technical_ok']:
        for it in res['issues']:
            print('  ISSUE:', it)
        sys.exit(1)


if __name__ == '__main__':
    main()
