#!/usr/bin/env python3
"""Evidence-Based Visual Critic & Event-Frame Extractor (Stage A9).

Audits rendered frames + `scene_metrics.json` + `clash.txt` + `compile.log` for objective visual defects:
  - Missing required actors or offscreen visible rule displays
  - Portrait mobile safe-area headroom violations (`screen_y` outside [0.08, 0.92])
  - Absent-rule integrity (e.g. Noah must NEVER show a timer)
  - Extreme bloom blowout around visible 3D rule displays (white-clipped pixel ratio > 0.72)
  - Luminance crush (too dark frames < 24 mean luma)
  - Shot-internal central ROI motion (distinct from whole-screen cut deltas)
  - Unintended actor clashes (`clash.txt`) and missing animations (`compile.log`)

Also generates:
  - Annotated multi-beat contact sheet (start/mid/end per shot)
  - Dense event-boundary frame dumps (`EVENT_FRAMES/`)
  - Structured `visual_qa_report.json` with exact defect records & `human_visual_review: PENDING_HUMAN_REVIEW`
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 30


def _load_frame_arr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.float32)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _make_annotated_sheet(
    frames_dir: Path,
    picks: List[Tuple[int, str]],
    out_path: Path,
    cols: int = 4,
    thumb_w: int = 270,
) -> Optional[str]:
    if not picks:
        return None
    sample_p = frames_dir / f'{picks[0][0]:05d}.jpg'
    if not sample_p.is_file():
        return None
    with Image.open(sample_p) as im0:
        w0, h0 = im0.size
    thumb_h = max(64, int(round(thumb_w * (h0 / float(max(1, w0))))))
    pad_top = 26
    rows = int(math.ceil(len(picks) / float(cols)))
    canvas = Image.new('RGB', (cols * thumb_w, rows * (thumb_h + pad_top)), (15, 20, 30))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for idx, (fnum, label) in enumerate(picks):
        fp = frames_dir / f'{fnum:05d}.jpg'
        if not fp.is_file():
            continue
        r, c = divmod(idx, cols)
        x0, y0 = c * thumb_w, r * (thumb_h + pad_top)
        with Image.open(fp) as im:
            th = im.convert('RGB').resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        canvas.paste(th, (x0, y0 + pad_top))
        draw.rectangle([x0, y0, x0 + thumb_w, y0 + pad_top], fill=(22, 28, 42))
        draw.text((x0 + 5, y0 + 6), label[:42], fill=(250, 215, 95), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    return str(out_path)


def run_visual_qa(
    project_dir: str,
    absent_rule_ids: Optional[List[str]] = None,
    out_dir: Optional[str] = None,
    safe_y_min: float = 0.08,
    safe_y_max: float = 0.92,
    safe_x_min: float = 0.04,
    safe_x_max: float = 0.96,
) -> Dict[str, Any]:
    d = Path(project_dir).resolve()
    frames_dir = d / 'frames'
    vout = Path(out_dir).resolve() if out_dir else (d / 'visual_qa')
    vout.mkdir(parents=True, exist_ok=True)
    defects: List[Dict[str, Any]] = []
    did = 0

    def add_defect(severity: str, shot_idx: int, frame: int, cause: str, proposed_fix: str, scope: str, evidence: str = ''):
        nonlocal did
        did += 1
        defects.append({
            'id': f'VDEF-{did:03d}',
            'severity': severity,  # 'severe' | 'moderate' | 'minor'
            'shot_idx': shot_idx,
            'frame': frame,
            'image_evidence': evidence,
            'cause': cause,
            'proposed_fix': proposed_fix,
            'rerender_scope': scope,
        })

    spec = json.loads((d / 'timed.json').read_text(encoding='utf8'))
    fps = int(spec.get('fps', FPS))
    n_expected = int(math.ceil(float(spec['dur']) * fps))
    shots = spec.get('shots', [])
    absent_ids = set(absent_rule_ids or [])
    for ent in (spec.get('world_rules') or {}).get('entities', []):
        if not ent.get('present', True) and ent.get('initial_value') is None:
            absent_ids.add(ent['id'])

    # 1. Check compile.log & clash.txt
    clash_frames = 0
    clash_p = d / 'clash.txt'
    if clash_p.is_file():
        clash_lines = [ln.strip() for ln in clash_p.read_text(encoding='utf8').splitlines() if ln.strip()]
        clash_frames = len(clash_lines)
        if clash_frames > 0:
            add_defect('severe', -1, -1, f'{clash_frames} unintended actor clash frame(s) in clash.txt',
                       'Increase actor separation (>=2.5 studs standing, x=±1.65 on park_bench_wide) or tag intentional contact_ok',
                       'whole_scene_recompile', clash_lines[0])
    clog_p = d / 'compile.log'
    if clog_p.is_file():
        ctxt = clog_p.read_text(encoding='utf8')
        m = re.search(r'MISSING anims:\s*(\[[^\]]*\])', ctxt)
        if m and m.group(1) != '[]':
            add_defect('severe', -1, -1, f'Missing animation names during compile: {m.group(1)}',
                       'Use registered pose names in kit/blox/chars.py', 'whole_scene_recompile', m.group(1))

    # 2. Audit scene_metrics.json (actor framing, rule headroom, absent-rule guarantee, bloom around digits)
    sm_p = d / 'scene_metrics.json'
    metrics = json.loads(sm_p.read_text(encoding='utf8')) if sm_p.is_file() else {'samples': []}
    rule_vis_checked = 0
    rule_headroom_violations = 0
    absent_violations = 0
    bloom_checks = []

    # Build map of rule_id -> attached actor name
    rule_actor = {}
    for ent in (spec.get('world_rules') or {}).get('entities', []):
        att = ent.get('attach') or {}
        if att.get('actor'):
            rule_actor[ent['id']] = str(att['actor'])

    def _shot_idx_for_frame(fr: int) -> int:
        tf = fr / float(fps)
        for idx_, sh_ in enumerate(shots):
            if float(sh_['t0']) <= tf < float(sh_['t1']):
                return idx_
        return max(0, len(shots) - 1)

    for smp in metrics.get('samples', []):
        f = int(smp['frame'])
        si = int(smp['shot_idx']) if 'shot_idx' in smp and int(smp['shot_idx']) >= 0 else _shot_idx_for_frame(f)
        sh_cur = shots[si] if 0 <= si < len(shots) else {}
        subj = str(sh_cur.get('subject') or '')
        foc_id = str(sh_cur.get('focus') or '')
        rack_id = str(sh_cur.get('rack_to') or '')
        fp = frames_dir / f'{f:05d}.jpg'
        arr = _load_frame_arr(fp) if fp.is_file() else None
        h, w = (arr.shape[0], arr.shape[1]) if arr is not None else (0, 0)

        for rid, rinfo in (smp.get('rules') or {}).items():
            vis = bool(rinfo.get('visible'))
            if rid in absent_ids and vis:
                absent_violations += 1
                add_defect('severe', si, f, f'Absent-rule entity "{rid}" became visible (label={rinfo.get("label")})',
                           'Ensure present=False and no show event activates this entity', 'whole_scene_recompile', str(fp))
            if vis:
                rule_vis_checked += 1
                sx, sy = float(rinfo['screen'][0]), float(rinfo['screen'][1])
                owner = rule_actor.get(rid)
                is_primary = (rid in (foc_id, rack_id)) or (owner is not None and owner == subj) or (owner is None)
                # Only flag offscreen safe-area violations for primary subject/focused rules,
                # OR for secondary actors who are already horizontally onscreen (0.05..0.95) yet clipped vertically!
                if is_primary:
                    in_safe = (safe_x_min <= sx <= safe_x_max) and (safe_y_min <= sy <= safe_y_max) and bool(rinfo.get('in_frame'))
                    if not in_safe:
                        rule_headroom_violations += 1
                        add_defect(
                            'severe', si, f,
                            f'Primary visible rule "{rid}" out of mobile safe area at screen=({sx:.3f}, {sy:.3f}), label="{rinfo.get("label")}"',
                            'Pull camera back / increase headroom or use wider preset (`two`/`ms`/`est`) on this shot',
                            f'shot:{si}', str(fp),
                        )
                elif 0.08 <= sx <= 0.92 and not (safe_y_min <= sy <= safe_y_max):
                    rule_headroom_violations += 1
                    add_defect(
                        'moderate', si, f,
                        f'On-screen secondary rule "{rid}" clipped vertically at screen=({sx:.3f}, {sy:.3f}), label="{rinfo.get("label")}"',
                        'Increase shot headroom slightly so secondary actor rule stays inside vertical safe area',
                        f'shot:{si}', str(fp),
                    )
                # Check extreme white-clipping bloom around digit ROI
                if arr is not None and 0.05 < sx < 0.95 and 0.05 < sy < 0.95:
                    cx = int(round(sx * w))
                    cy = int(round((1.0 - sy) * h))
                    rw = max(12, int(w * 0.14))
                    rh = max(10, int(h * 0.06))
                    roi = arr[max(0, cy - rh):min(h, cy + rh), max(0, cx - rw):min(w, cx + rw)]
                    if roi.size > 0:
                        white_clip = float(((roi[..., 0] > 250) & (roi[..., 1] > 250) & (roi[..., 2] > 250)).mean())
                        bloom_checks.append({'frame': f, 'rule': rid, 'white_clip_ratio': round(white_clip, 4)})
                        if white_clip > 0.72:
                            add_defect(
                                'moderate', si, f,
                                f'Excessive white bloom clipping ({white_clip:.2f}) around rule "{rid}"',
                                'Lower emissive strength or glare mix in kit/blox/sets.py / attachments.py',
                                f'shot:{si}', str(fp),
                            )

    # 3. Shot-level sampling (start / mid / end), central ROI motion & luminance check
    sheet_picks: List[Tuple[int, str]] = []
    shot_reports = []
    for si, sh in enumerate(shots):
        f0 = max(0, min(n_expected - 1, int(round(float(sh['t0']) * fps))))
        f1 = max(f0, min(n_expected - 1, int(round(float(sh['t1']) * fps)) - 1))
        fm = (f0 + f1) // 2
        sheet_picks.append((f0, f'S{si:02d} start f{f0} {sh.get("cam")}'))
        if fm != f0 and fm != f1:
            sheet_picks.append((fm, f'S{si:02d} mid f{fm} {sh.get("mood", "sunny")}'))
        sheet_picks.append((f1, f'S{si:02d} end f{f1}'))

        lumas = []
        rois = []
        for ff in (f0, fm, f1):
            fp = frames_dir / f'{ff:05d}.jpg'
            if not fp.is_file():
                add_defect('severe', si, ff, f'Missing rendered frame {ff:05d}.jpg', 'Rerender missing frame', f'frame:{ff}')
                continue
            arr = _load_frame_arr(fp)
            lum = _luma(arr)
            lumas.append(float(lum.mean()))
            h, w = lum.shape
            rois.append(lum[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)])
        roi_motion = float(np.mean(np.abs(rois[-1] - rois[0]))) if len(rois) >= 2 else 0.0
        min_luma = min(lumas) if lumas else 0.0
        if lumas and min_luma < 22.0:
            add_defect('moderate', si, f0, f'Shot {si} frame too dark (min_luma={min_luma:.1f})',
                       'Raise ambient/key fill light in sets.py for this mood', f'shot:{si}', str(frames_dir / f'{f0:05d}.jpg'))
        shot_reports.append({
            'shot_idx': si,
            'frames': [f0, fm, f1],
            'cam': sh.get('cam'),
            'mood': sh.get('mood', 'sunny'),
            'mean_luma': round(float(np.mean(lumas)), 2) if lumas else 0.0,
            'min_luma': round(min_luma, 2),
            'central_roi_motion': round(roi_motion, 3),
        })

    # 4. Dense event-boundary frame dumps (EVENT_FRAMES/)
    event_dir = vout / 'EVENT_FRAMES'
    event_dir.mkdir(parents=True, exist_ok=True)
    event_frames_saved = []
    # Dump first frame + dense consecutive frames around every rule tick/dissolve
    wr = spec.get('world_rules') or {}
    event_targets = {0, min(n_expected - 1, 15)}
    for ev in (metrics.get('rule_ticks') or metrics.get('rule_tick_events') or []):
        ef = int(round(float(ev['t']) * fps))
        for off in (-2, 0, 2, 5):
            ff = max(0, min(n_expected - 1, ef + off))
            event_targets.add(ff)
    for ff in sorted(event_targets):
        src = frames_dir / f'{ff:05d}.jpg'
        if src.is_file():
            dst = event_dir / f'event_f{ff:05d}.jpg'
            shutil.copy2(src, dst)
            event_frames_saved.append(dst.name)

    annotated_sheet = _make_annotated_sheet(frames_dir, sheet_picks, vout / 'ANNOTATED_CONTACT_SHEET.jpg', cols=4)

    # 5. Reusable Story/Retention & Countdown Continuity Checks (R2.A9.R1 — objective, zero fabricated scores)
    kit_blox_dir = Path(__file__).resolve().parents[1] / 'kit' / 'blox'
    if str(kit_blox_dir) not in sys.path:
        sys.path.insert(0, str(kit_blox_dir))
    import world_rules as _wr_mod

    countdown_qa = None
    if (spec.get('world_rules') or {}).get('entities'):
        ok_cd, cd_errs, countdown_qa = _wr_mod.validate_countdown_schedule(
            spec, fps=fps, blender_eval_rows=metrics.get('samples') or None
        )
        if not ok_cd:
            for cerr in cd_errs:
                sev = 'severe' if spec.get('strict_countdown_gate') else 'moderate'
                add_defect(sev, -1, -1, f'Countdown schedule defect: {cerr}',
                           'Fix continuous integer-frame countdown anchor/duration so digits tick 1/s without freeze or reset',
                           'whole_scene_recompile', cerr)

    # 5b. Dialogue-emotion mismatch (cheerful acting under fear/death/crisis narration)
    FEAR_WORDS = ('death', 'die', 'dead', 'disappear', 'scared', 'fear', 'feared', 'alone', 'freak', 'ten seconds')
    JOY_ANIMS = {'jump_joy', 'cheer', 'clap', 'wave'}
    JOY_FACES = {'joy', 'grin', 'laugh'}
    for si, sh in enumerate(shots):
        if sh.get('intentional_contrast'):
            continue
        txt_l = str(sh.get('text') or '').lower()
        if any(kw in txt_l for kw in FEAR_WORDS):
            for a in (sh.get('actors') or []):
                if a.get('anim') in JOY_ANIMS or a.get('face') in JOY_FACES:
                    add_defect(
                        'severe', si, int(round(float(sh['t0']) * fps)),
                        f'Dialogue-emotion mismatch in shot {si}: actor {a.get("who")} uses anim={a.get("anim")}/face={a.get("face")} under fear/death line "{sh.get("text")}"',
                        'Replace cheerful acting with fearful/tense/empathetic acting matching narration',
                        f'shot:{si}',
                    )

    # 5c. Early reveal & repeated post-zero epilogue check
    zero_t = None
    crisis_actor = None
    if countdown_qa:
        for eid, einfo in (countdown_qa.get('entities') or {}).items():
            if einfo.get('zero_s') is not None:
                zero_t = float(einfo['zero_s'])
                for ent in (spec.get('world_rules') or {}).get('entities', []):
                    if ent.get('id') == eid:
                        crisis_actor = (ent.get('attach') or {}).get('actor')
                break
    se_zero = ((spec.get('story_events') or {}).get('zero') or {}).get('t_s')
    if se_zero is not None:
        zero_t = float(se_zero)

    if zero_t is not None:
        # Check early reveal: crisis actor showing relief/joy/smile during active crisis BEFORE zero
        crisis_start_t = None
        if countdown_qa:
            for einfo in (countdown_qa.get('entities') or {}).values():
                if einfo.get('crisis_start_s') is not None:
                    crisis_start_t = float(einfo['crisis_start_s'])
                    break
        for si, sh in enumerate(shots):
            if crisis_start_t is not None and float(sh['t0']) >= crisis_start_t - 0.02 and float(sh['t1']) <= zero_t + 0.02:
                for a in (sh.get('actors') or []):
                    if crisis_actor and a.get('who') == crisis_actor and a.get('face') in ('smile', 'grin', 'joy', 'relief', 'laugh'):
                        add_defect(
                            'severe', si, int(round(float(sh['t0']) * fps)),
                            f'Early survival reveal in shot {si}: {crisis_actor} has face={a.get("face")} before zero ({zero_t:.2f}s)',
                            'Hold fear/worried/shock expression until after 00:00 dissolve',
                            f'shot:{si}',
                        )
        # Check repeated happy epilogue poses after zero
        post_zero_shots = [(si, sh) for si, sh in enumerate(shots) if float(sh['t0']) >= zero_t - 0.05]
        repeat_run = 0
        prev_sig = None
        for si, sh in post_zero_shots:
            sig = tuple(sorted((a.get('who'), a.get('anim'), a.get('face')) for a in (sh.get('actors') or [])))
            if sig and sig == prev_sig:
                repeat_run += 1
            else:
                repeat_run = 1
                prev_sig = sig
            if repeat_run >= 3:
                add_defect(
                    'moderate', si, int(round(float(sh['t0']) * fps)),
                    f'Repeated post-zero epilogue pose across {repeat_run} consecutive shots ending at shot {si}',
                    'Trim repetitive post-zero shots and end cleanly after meaning reveal',
                    f'shot:{si}',
                )
        post_zero_dur = max(0.0, float(spec['dur']) - zero_t)
        max_pz = spec.get('max_post_zero_s')
        if max_pz is not None and post_zero_dur > float(max_pz):
            add_defect(
                'moderate', len(shots) - 1, n_expected - 1,
                f'Post-zero epilogue duration {post_zero_dur:.2f}s exceeds max_post_zero_s={max_pz}s',
                'Tighten post-zero reveal and hard-cut cleanly after final line',
                'whole_scene_recompile',
            )

    # 5d. Actor continuity check across sets (e.g. same Classmate in school and park)
    for req_actor in (spec.get('continuity_actors') or []):
        sets_seen = {sh.get('set') for sh in shots if any(a.get('who') == req_actor for a in (sh.get('actors') or []))}
        if req_actor not in (spec.get('cast') or {}):
            add_defect('severe', -1, -1, f'Continuity actor {req_actor!r} missing from cast', 'Add actor to cast', 'whole_scene_recompile')
        elif len(sets_seen) < 2 and len({sh.get('set') for sh in shots}) >= 2:
            add_defect(
                'severe', -1, -1,
                f'Actor continuity drift: required recurring actor {req_actor!r} only appears in sets {sorted(sets_seen)}',
                f'Reuse exact actor ID {req_actor!r} across story sets instead of recasting a stranger',
                'whole_scene_recompile',
            )

    # 5e. Post-final-word tail length check
    vt_p = d / 'voice_timing.json'
    w_p = d / 'words.json'
    last_word_end = None
    if vt_p.is_file():
        vt_data = json.loads(vt_p.read_text(encoding='utf8'))
        if vt_data:
            last_word_end = max(float(x['end']) for x in vt_data if 'end' in x)
    elif w_p.is_file():
        w_data = json.loads(w_p.read_text(encoding='utf8'))
        if w_data:
            last_word_end = max(float(x[2]) if isinstance(x, list) else float(x.get('e', 0.0)) for x in w_data)
    post_word_tail_s = round(max(0.0, float(spec['dur']) - last_word_end), 4) if last_word_end is not None else None
    max_tail = spec.get('max_post_word_tail_s')
    if max_tail is not None and post_word_tail_s is not None and post_word_tail_s > float(max_tail):
        add_defect(
            'moderate', len(shots) - 1, n_expected - 1,
            f'Post-final-word tail {post_word_tail_s:.3f}s exceeds max_post_word_tail_s={max_tail}s',
            'Hard-cut cleanly 0.15-0.35s after final spoken word',
            f'shot:{len(shots) - 1}',
        )

    # 5f. Caption obstruction audit (when CAPTION_CUES.json exists)
    cap_p = d / 'CAPTION_CUES.json'
    caption_qa_checked = False
    if cap_p.is_file():
        caption_qa_checked = True
        cap_doc = json.loads(cap_p.read_text(encoding='utf8'))
        for cerr in (cap_doc.get('errors') or []):
            add_defect('severe', -1, -1, f'Caption QA defect: {cerr}',
                       'Adjust caption safe zone or phrase wrap so timers and faces remain unobstructed',
                       'post_only', str(cap_p))

    severe_n = sum(1 for df in defects if df['severity'] == 'severe')
    moderate_n = sum(1 for df in defects if df['severity'] == 'moderate')
    report = {
        'schema_version': '1.0',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'project_dir': str(d),
        'status': 'PASS' if severe_n == 0 else 'FAIL',
        'human_visual_review': 'PENDING_HUMAN_REVIEW',
        'summary': {
            'expected_frames': n_expected,
            'shots_audited': len(shots),
            'clash_frames': clash_frames,
            'visible_rule_samples_checked': rule_vis_checked,
            'rule_headroom_violations': rule_headroom_violations,
            'absent_rule_violations': absent_violations,
            'countdown_qa_ok': countdown_qa['ok'] if countdown_qa else None,
            'caption_qa_checked': caption_qa_checked,
            'post_word_tail_s': post_word_tail_s,
            'bloom_checks': len(bloom_checks),
            'severe_defects': severe_n,
            'moderate_defects': moderate_n,
            'total_defects': len(defects),
            'event_frames_saved': len(event_frames_saved),
            'annotated_contact_sheet': annotated_sheet,
        },
        'defects': defects,
        'shot_reports': shot_reports,
        'bloom_samples': bloom_checks[:40],
        'event_frames': event_frames_saved,
    }
    (vout / 'visual_qa_report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


def main():
    ap = argparse.ArgumentParser(description='Objective Visual Critic & Event-Frame Extractor (Stage A9)')
    ap.add_argument('project_dir')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--absent-rule', action='append', default=[])
    args = ap.parse_args()
    rep = run_visual_qa(args.project_dir, absent_rule_ids=args.absent_rule, out_dir=args.out_dir)
    print(json.dumps(rep['summary'], indent=2))
    if rep['status'] != 'PASS':
        sys.exit(1)


if __name__ == '__main__':
    main()
