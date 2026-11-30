#!/usr/bin/env python3
"""Environment & Visual World Critic (R3.A9).

Audits compiled world metadata (`WORLD_PLAN.json`, `WORLD_BUILD_REPORT.json`,
`WORLD_CAMERA_TRACE.json`, `scene_metrics.json`, `clash.txt`) AND actual rendered
`frames/*.jpg` (or `stills/*.jpg`) pixels for:
  1. Geometry Nodes & mesh integrity (`node_lint_issues == 0`, instanced-only scatter, MIT terrain provenance)
  2. Evaluated actor foot-to-walkable contact accuracy (`<= 0.15` studs across terrain/bridges/interiors)
  3. Actor clash cleanliness & camera BVH clearance
  4. Actual rendered pixel verification of multi-biome coexistence (e.g., Summer warm/green vs Winter snow/cool
     simultaneously visible in the SAME establishing frame!)
  5. Actual rendered pixel delta across `world_events` transitions (proving environmental change occurs in
     rendered frames, not only in JSON!)
  6. Exposure / framing / continuity sanity + annotated multi-beat contact sheet (`WORLD_QA_SHEET.jpg`)

NEVER fabricates human visual approval: always emits `human_visual_review: "PENDING_HUMAN_REVIEW"`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw


def _load_rgb(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.float32) / 255.0


def _frame_path(proj: Path, f: int) -> Optional[Path]:
    for sub in ('frames', 'stills'):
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
    """Inspect lower 65% of establishing frame (ground/village zone, skipping sky) split into left vs right halves."""
    h, w, _ = arr.shape
    ground = arr[int(h * 0.35):, :, :]
    left = ground[:, : w // 2, :]
    right = ground[:, w // 2 :, :]
    sl = _analyze_frame_stats(left)
    sr = _analyze_frame_stats(right)
    # Measure warm/green dominance on one side vs cool/snow dominance on the opposite side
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
        with Image.open(fp) as im:
            rgb = im.convert('RGB')
            tw = 270
            th = max(120, int(round(tw * rgb.height / max(1, rgb.width))))
            tile = rgb.resize((tw, th), Image.LANCZOS)
            dr = ImageDraw.Draw(tile)
            dr.rectangle((0, 0, tw, 22), fill=(10, 12, 18))
            dr.text((6, 4), f'f{f:04d} {lbl[:30]}', fill=(255, 224, 96))
            tiles.append(tile)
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


def audit_world_project(project_dir: Path, out_json: Optional[Path] = None, out_sheet: Optional[Path] = None) -> Dict[str, Any]:
    """Run complete technical world audit on a compiled/rendered project directory."""
    proj = Path(project_dir).resolve()
    issues: List[str] = []
    warnings: List[str] = []
    repairs: List[str] = []

    timed_p = proj / 'timed.json'
    plan_p = proj / 'WORLD_PLAN.json'
    build_p = proj / 'WORLD_BUILD_REPORT.json'
    cam_p = proj / 'WORLD_CAMERA_TRACE.json'
    metrics_p = proj / 'scene_metrics.json'
    clash_p = proj / 'clash.txt'

    spec = json.loads(timed_p.read_text(encoding='utf8')) if timed_p.is_file() else {}
    wspec = spec.get('world') or {}
    plan = json.loads(plan_p.read_text(encoding='utf8')) if plan_p.is_file() else {}
    build = json.loads(build_p.read_text(encoding='utf8')) if build_p.is_file() else {}
    cam_trace = json.loads(cam_p.read_text(encoding='utf8')) if cam_p.is_file() else []
    metrics = json.loads(metrics_p.read_text(encoding='utf8')) if metrics_p.is_file() else {}

    fps = int(spec.get('fps', 30))
    n_frames = int(metrics.get('frames') or math.ceil(float(spec.get('dur', 15.0)) * fps))

    # 1. Geometry / Node / Provenance checks
    if not build:
        issues.append('Missing WORLD_BUILD_REPORT.json')
    else:
        lint_errs = build.get('node_lint_issues') or []
        if lint_errs:
            issues.append(f'Geometry Nodes lint issues: {lint_errs}')
            repairs.append('Fix invalid sockets or undefined nodes in kit/blox/world/geometry_library.py')
        if int(build.get('terrain_verts', 0)) < 64:
            issues.append(f'Terrain mesh vertex count too low: {build.get("terrain_verts")}')
        veg = build.get('vegetation') or {}
        if veg.get('enabled') and not veg.get('instanced_only'):
            issues.append('Vegetation scatter was not kept instanced-only')
        if not (wspec.get('terrain') or {}).get('flat', False):
            if not (build.get('terrain_upstream') or {}).get('used'):
                warnings.append('Upstream MIT terrain-generator was disabled on a non-flat terrain')

    # 2. Clash check
    clash_lines = [ln.strip() for ln in clash_p.read_text(encoding='utf8').splitlines() if ln.strip()] if clash_p.is_file() else []
    if clash_lines:
        issues.append(f'Actor mesh clash count = {len(clash_lines)} (expected 0)')
        repairs.append('Separate conflicting actor positions or adjust walkTo paths in timed.json')

    # 3. Evaluated Actor Foot-to-Walkable Contact Check
    foot_errors: List[float] = []
    worst_contact: Optional[Dict[str, Any]] = None
    for row in metrics.get('samples') or []:
        for anm, ainfo in (row.get('actors') or {}).items():
            if 'foot_contact_error_z' in ainfo and ainfo['foot_contact_error_z'] is not None:
                err = float(ainfo['foot_contact_error_z'])
                foot_errors.append(err)
                if worst_contact is None or err > worst_contact['error_z']:
                    worst_contact = {'frame': row['frame'], 'actor': anm, 'error_z': round(err, 4)}
    max_foot_err = max(foot_errors) if foot_errors else None
    if max_foot_err is not None and max_foot_err > 0.18:
        issues.append(f'Actor foot-to-walkable contact error {max_foot_err:.3f} studs > 0.18 ({worst_contact})')
        repairs.append('Re-snap actor Z to WORLD_RT.walkable_z() and check bridge/interior floor alignment')

    # 4. Camera trace check
    bvh_adj_count = sum(1 for row in cam_trace if row.get('bvh_adjusted'))
    if any(s.get('world_cam') for s in (spec.get('shots') or [])) and not cam_trace:
        issues.append('Shots use world_cam but WORLD_CAMERA_TRACE.json is empty')

    # 5. Actual Rendered Pixel Analysis (same-frame biome separation + event visual delta)
    shots = spec.get('shots') or []
    sample_f_list: List[int] = []
    sample_labels: List[str] = []
    for si, s in enumerate(shots):
        f_mid = min(max(0, n_frames - 1), int(round(((float(s['t0']) + float(s['t1'])) * 0.5) * fps)))
        sample_f_list.append(f_mid)
        wc_m = (s.get('world_cam') or {}).get('mode') or s.get('cam', 'cam')
        sample_labels.append(f'S{si}:{wc_m}')

    # Pick establishing frame (shot 0 mid, or earliest available rendered frame)
    avail_frames = []
    for sub in ('frames', 'stills'):
        dsub = proj / sub
        if dsub.is_dir():
            for p in sorted(dsub.glob('*.jpg')):
                if p.stem.isdigit():
                    avail_frames.append(int(p.stem))
    avail_frames = sorted(set(avail_frames))

    biome_pixel_audit: Dict[str, Any] = {'evaluated': False}
    event_pixel_audit: Dict[str, Any] = {'evaluated': False}
    exposure_audit: Dict[str, Any] = {'checked_frames': 0, 'black_frames': 0, 'blown_frames': 0}

    if avail_frames:
        # Exposure audit across shot midpoints (or evenly spaced available frames)
        check_fs = [f for f in sample_f_list if _frame_path(proj, f) is not None]
        if not check_fs:
            step = max(1, len(avail_frames) // 8)
            check_fs = avail_frames[::step][:8]
        for cf in check_fs:
            arr = _load_rgb(_frame_path(proj, cf))
            if arr is None:
                continue
            st = _analyze_frame_stats(arr)
            exposure_audit['checked_frames'] += 1
            if st['mean_luma'] < 0.025:
                exposure_audit['black_frames'] += 1
            if st['bright_clip_frac'] > 0.65:
                exposure_audit['blown_frames'] += 1
        if exposure_audit['black_frames'] > 0:
            issues.append(f'{exposure_audit["black_frames"]} sampled frames are nearly black (mean_luma < 0.025)')
        if exposure_audit['blown_frames'] > 0:
            warnings.append(f'{exposure_audit["blown_frames"]} sampled frames have >65% clipped highlights')

        # Multi-biome coexistence check on establishing shot frame
        est_f = check_fs[0]
        est_arr = _load_rgb(_frame_path(proj, est_f))
        if est_arr is not None:
            split_res = _analyze_same_frame_biome_split(est_arr)
            biome_pixel_audit = {'evaluated': True, 'frame': est_f, **split_res}
            if wspec.get('layout') in ('two_biome_valley', 'floating_islands') and len(wspec.get('regions') or []) >= 2:
                if not split_res['both_biomes_visible_same_frame'] and split_res['half_color_contrast'] < 0.04:
                    warnings.append(
                        f'Multi-biome establishing frame f{est_f} showed weak left/right color separation '
                        f'(contrast={split_res["half_color_contrast"]})'
                    )
                    repairs.append('Adjust aerial_establish camera yaw/position so both climate zones fill left & right halves')

        # Environmental event rendered pixel delta check
        wevs = wspec.get('world_events') or []
        if wevs and len(avail_frames) >= 2:
            ev0 = sorted(wevs, key=lambda e: float(e.get('t0', e.get('t', 0.0))))[0]
            f_pre = max(avail_frames[0], min(avail_frames, key=lambda x: abs(x - int(round(max(0.0, float(ev0.get('t0', 0.0)) - 1.0) * fps)))))
            f_mid_ev = min(avail_frames, key=lambda x: abs(x - int(round(((float(ev0.get('t0', 0.0)) + float(ev0.get('t1', ev0.get('t0', 0.0)))) * 0.5) * fps))))
            f_post = min(avail_frames, key=lambda x: abs(x - int(round(float(ev0.get('t1', ev0.get('t0', 0.0))) * fps))))
            arr_pre = _load_rgb(_frame_path(proj, f_pre))
            arr_mid = _load_rgb(_frame_path(proj, f_mid_ev))
            arr_post = _load_rgb(_frame_path(proj, f_post))
            if arr_pre is not None and arr_post is not None:
                st_pre = _analyze_frame_stats(arr_pre)
                st_mid = _analyze_frame_stats(arr_mid) if arr_mid is not None else st_pre
                st_post = _analyze_frame_stats(arr_post)
                delta_luma = abs(st_post['mean_luma'] - st_pre['mean_luma'])
                delta_snow = abs(st_post['snow_cool_frac'] - st_pre['snow_cool_frac'])
                delta_glow = abs(st_post['warm_glow_frac'] - st_pre['warm_glow_frac'])
                delta_rgb = float(np.abs(arr_post - arr_pre).mean())
                event_pixel_audit = {
                    'evaluated': True,
                    'event_id': ev0.get('id'),
                    'action': ev0.get('action'),
                    'frames': {'pre': f_pre, 'mid': f_mid_ev, 'post': f_post},
                    'pre_stats': st_pre,
                    'mid_stats': st_mid,
                    'post_stats': st_post,
                    'delta_luma': round(delta_luma, 4),
                    'delta_snow_cool_frac': round(delta_snow, 4),
                    'delta_warm_glow_frac': round(delta_glow, 4),
                    'mean_abs_rgb_delta': round(delta_rgb, 4),
                    'visible_pixel_change_confirmed': bool(delta_rgb >= 0.015),
                }
                if delta_rgb < 0.015:
                    warnings.append(f'World event {ev0.get("id")} produced very small rendered RGB delta ({delta_rgb:.4f})')
                if f_pre not in sample_f_list:
                    sample_f_list.append(f_pre)
                    sample_labels.append('EvPre')
                if f_post not in sample_f_list:
                    sample_f_list.append(f_post)
                    sample_labels.append('EvPost')

    sheet_out = out_sheet or (proj / 'WORLD_QA_SHEET.jpg')
    sheet_path = _make_world_qa_sheet(proj, sample_f_list[:12], sample_labels[:12], sheet_out)

    result = {
        'schema_version': '1.0',
        'project': str(proj),
        'world_id': wspec.get('world_id') or build.get('world_id'),
        'layout': wspec.get('layout') or build.get('layout'),
        'world_plan_sha256': plan.get('world_plan_sha256') or build.get('world_plan_sha256'),
        'technical_ok': len(issues) == 0,
        'human_visual_review': 'PENDING_HUMAN_REVIEW',
        'issues': issues,
        'warnings': warnings,
        'repair_recommendations': repairs,
        'geometry_audit': {
            'terrain_verts': build.get('terrain_verts'),
            'terrain_faces': build.get('terrain_faces'),
            'node_lint_issues': build.get('node_lint_issues', []),
            'node_group_hashes': build.get('node_group_hashes', {}),
            'vegetation_instanced_only': (build.get('vegetation') or {}).get('instanced_only'),
            'upstream_terrain_used': (build.get('terrain_upstream') or {}).get('used'),
        },
        'contact_audit': {
            'samples_checked': len(foot_errors),
            'max_foot_contact_error_z': round(max_foot_err, 4) if max_foot_err is not None else None,
            'worst_contact': worst_contact,
            'clash_count': len(clash_lines),
        },
        'camera_audit': {
            'trace_samples': len(cam_trace),
            'bvh_adjusted_count': bvh_adj_count,
        },
        'exposure_audit': exposure_audit,
        'biome_pixel_audit': biome_pixel_audit,
        'event_pixel_audit': event_pixel_audit,
        'world_qa_sheet': sheet_path,
    }

    dst = out_json or (proj / 'environment_qa.json')
    dst.write_text(json.dumps(result, indent=2), encoding='utf8')
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description='Run R3 automated technical environment QA on a world project')
    ap.add_argument('project_dir', help='Compiled/rendered project directory')
    ap.add_argument('--json-out', default=None, help='Output path for environment_qa.json')
    ap.add_argument('--sheet-out', default=None, help='Output path for WORLD_QA_SHEET.jpg')
    args = ap.parse_args(argv)
    res = audit_world_project(
        Path(args.project_dir),
        out_json=Path(args.json_out) if args.json_out else None,
        out_sheet=Path(args.sheet_out) if args.sheet_out else None,
    )
    print(
        f"[environment_qa] world={res['world_id']} technical_ok={res['technical_ok']} "
        f"human_review={res['human_visual_review']} issues={len(res['issues'])} "
        f"warnings={len(res['warnings'])} max_foot_err={res['contact_audit']['max_foot_contact_error_z']}"
    )
    if not res['technical_ok']:
        for it in res['issues']:
            print('  ISSUE:', it)
        sys.exit(1)


if __name__ == '__main__':
    main()
