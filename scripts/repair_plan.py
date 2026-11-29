#!/usr/bin/env python3
"""Dependency-Aware Targeted Repair Planner & Before/After Reporter (Stage A9).

Consumes `visual_qa_report.json` (before) and optional post-repair `visual_qa_report.json` (after),
builds a bounded repair plan (max 2 iterations) detailing invalidated keys & exact re-render scope,
and writes `DEFECT_REPAIR_REPORT.md`.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def build_repair_plan(before_report: Dict[str, Any], iteration: int = 1, max_iterations: int = 2) -> Dict[str, Any]:
    if iteration > max_iterations:
        return {
            'status': 'STOPPED_MAX_ITERATIONS',
            'iteration': iteration,
            'max_iterations': max_iterations,
            'actions': [],
        }
    defects = before_report.get('defects', [])
    affected_shots = sorted({int(d['shot_idx']) for d in defects if int(d.get('shot_idx', -1)) >= 0})
    needs_compile = any(d.get('rerender_scope') == 'whole_scene_recompile' or str(d.get('rerender_scope', '')).startswith('shot:') for d in defects)

    actions = []
    for df in defects:
        actions.append({
            'defect_id': df['id'],
            'severity': df['severity'],
            'shot_idx': df['shot_idx'],
            'frame': df['frame'],
            'cause': df['cause'],
            'proposed_fix': df['proposed_fix'],
            'rerender_scope': df['rerender_scope'],
            'invalidates': ['render_key', 'scene.blend'] if needs_compile else ['frames'],
        })
    return {
        'schema_version': '1.0',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'iteration': iteration,
        'max_iterations': max_iterations,
        'compiler_scope_note': (
            'Current Blender scene compiler rebuilds scene.blend cleanly when camera/blocking changes; '
            'render_manifest.json automatically invalidates render_key while preserving unchanged Kokoro voice cache.'
        ),
        'affected_shots': affected_shots,
        'needs_scene_recompile': needs_compile,
        'voice_cache_reusable': True,
        'actions': actions,
    }


def write_before_after_report(
    before_report: Dict[str, Any],
    after_report: Dict[str, Any],
    repair_plan: Dict[str, Any],
    out_md: Path,
    title: str = 'Defect Detection & Targeted Repair Report (Stage A9)',
    notes: Optional[List[str]] = None,
) -> Path:
    bs = before_report['summary']
    as_ = after_report['summary']
    lines = [
        f'# {title}',
        '',
        f'- **Generated UTC**: `{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}`',
        f'- **Repair Iteration**: `{repair_plan["iteration"]} / {repair_plan["max_iterations"]}`',
        f'- **Voice Cache Reused**: `{repair_plan["voice_cache_reusable"]}`',
        f'- **Compiler Scope**: {repair_plan["compiler_scope_note"]}',
        '',
        '## Objective Before vs After Metrics',
        '',
        '| Metric | Before Repair | After Repair | Delta / Result |',
        '|---|---:|---:|---|',
        f'| Visual QA Status | `{before_report["status"]}` | `{after_report["status"]}` | {"REPAIRED -> PASS" if after_report["status"] == "PASS" and before_report["status"] != "PASS" else after_report["status"]} |',
        f'| Severe Defects | {bs["severe_defects"]} | {as_["severe_defects"]} | {as_["severe_defects"] - bs["severe_defects"]:+d} |',
        f'| Moderate Defects | {bs["moderate_defects"]} | {as_["moderate_defects"]} | {as_["moderate_defects"] - bs["moderate_defects"]:+d} |',
        f'| Rule Headroom Violations | {bs["rule_headroom_violations"]} | {as_["rule_headroom_violations"]} | {as_["rule_headroom_violations"] - bs["rule_headroom_violations"]:+d} |',
        f'| Absent-Rule Violations | {bs["absent_rule_violations"]} | {as_["absent_rule_violations"]} | {as_["absent_rule_violations"] - bs["absent_rule_violations"]:+d} |',
        f'| Actor Clash Frames | {bs["clash_frames"]} | {as_["clash_frames"]} | {as_["clash_frames"] - bs["clash_frames"]:+d} |',
        '',
        '## Detected Defects & Applied Fixes',
        '',
    ]
    if before_report.get('defects'):
        for df in before_report['defects']:
            lines.append(
                f'- **`{df["id"]}` ({df["severity"]})** shot `{df["shot_idx"]}` frame `{df["frame"]}`: '
                f'{df["cause"]} -> *Fix*: {df["proposed_fix"]} (`scope={df["rerender_scope"]}`)'
            )
    else:
        lines.append('- No defects detected in baseline run.')
    if notes:
        lines += ['', '## Additional Evidence Notes', ''] + [f'- {n}' for n in notes]
    lines += [
        '',
        f'- **Human Visual Review Status**: `{after_report["human_visual_review"]}` (automated metrics verify geometry/framing/luminance/clashes; human playback review remains required for final subjective sign-off).',
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text('\n'.join(lines) + '\n', encoding='utf8')
    return out_md


def main():
    ap = argparse.ArgumentParser(description='Generate repair plan and before/after visual QA report')
    ap.add_argument('--before', required=True, help='Path to before visual_qa_report.json')
    ap.add_argument('--after', default=None, help='Path to after visual_qa_report.json')
    ap.add_argument('--out-plan', required=True, help='Path to write repair_plan.json')
    ap.add_argument('--out-md', default=None, help='Path to write DEFECT_REPAIR_REPORT.md')
    ap.add_argument('--iteration', type=int, default=1)
    args = ap.parse_args()

    before = json.loads(Path(args.before).read_text(encoding='utf8'))
    plan = build_repair_plan(before, iteration=args.iteration)
    Path(args.out_plan).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_plan).write_text(json.dumps(plan, indent=2), encoding='utf8')
    if args.after and args.out_md:
        after = json.loads(Path(args.after).read_text(encoding='utf8'))
        write_before_after_report(before, after, plan, Path(args.out_md))
    print(json.dumps({'repair_actions': len(plan['actions']), 'affected_shots': plan['affected_shots']}, indent=2))


if __name__ == '__main__':
    main()
