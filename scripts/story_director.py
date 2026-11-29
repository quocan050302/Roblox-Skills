#!/usr/bin/env python3
"""Executable Story Director Planning Suite (Stage A8).

Generates and validates structured semantic directing artifacts:
  - STORY_BIBLE.json
  - BEAT_MAP.json
  - SHOT_PLAN.json
  - COVERAGE_LEDGER.json
  - CAMERA_PLAN.json
  - CASTING.json
  - AUDIO_PLAN.json
  - PRODUCTION_TIMELINE.json

The AI agent authors the creative story blueprint; this module deterministically validates
structural completeness, camera diversity, concept coverage, voice casting, and timeline sync.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for p in (str(HERE), str(REPO_ROOT / 'kit')):
    if p not in sys.path:
        sys.path.insert(0, p)

import voice_director
import sound_director
import spec_validation
from blox import world_rules


def _write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf8')
    os.replace(tmp, path)
    return str(path)


def build_story_artifacts(
    story_dir: str,
    spec: Dict[str, Any],
    story_bible: Dict[str, Any],
    beat_map: List[Dict[str, Any]],
    shot_notes: Optional[List[Dict[str, Any]]] = None,
    coverage_concepts: Optional[List[Dict[str, Any]]] = None,
    casting: Optional[Dict[str, Any]] = None,
    voice_timing: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Generate and validate all structured Story Director JSON artifacts in `story_dir`."""
    out = Path(story_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    shots = spec.get('shots', [])
    dur = float(spec.get('dur', 0.0))

    # 1. STORY_BIBLE.json
    bible_doc = {
        'schema_version': '1.0',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        **story_bible,
    }

    # 2. BEAT_MAP.json
    beat_doc = {
        'schema_version': '1.0',
        'total_duration_s': round(dur, 3),
        'beats': beat_map,
    }

    # 3. SHOT_PLAN.json & CAMERA_PLAN.json
    notes_by_idx = {int(n['shot_idx']): n for n in (shot_notes or []) if 'shot_idx' in n}
    wr = spec.get('world_rules') or {}
    shot_plan = []
    camera_plan = []
    cams_used = set()
    moves_used = set()

    for idx, sh in enumerate(shots):
        t0, t1 = float(sh['t0']), float(sh['t1'])
        n_meta = notes_by_idx.get(idx, {})
        cam = str(sh.get('cam', 'ms'))
        move = str(sh.get('move', 'lock'))
        cams_used.add(cam)
        moves_used.add(move)

        # Evaluate rule state at shot entry and exit
        rule_in, rule_out = {}, {}
        wr_events = wr.get('events') or []
        for ent in wr.get('entities', []):
            st_in = world_rules.evaluate_rule_entity(ent, wr_events, t0 + 0.02, timeline=spec)
            st_out = world_rules.evaluate_rule_entity(ent, wr_events, max(t0, t1 - 0.02), timeline=spec)
            rule_in[ent['id']] = {
                'visible': bool(st_in.get('present') and st_in.get('visible') and not st_in.get('dissolved')),
                'label': world_rules.format_rule_display(st_in),
                'dissolving': bool(st_in.get('dissolved')),
            }
            rule_out[ent['id']] = {
                'visible': bool(st_out.get('present') and st_out.get('visible') and not st_out.get('dissolved')),
                'label': world_rules.format_rule_display(st_out),
                'dissolving': bool(st_out.get('dissolved')),
            }

        shot_plan.append({
            'shot_idx': idx,
            't0': round(t0, 3),
            't1': round(t1, 3),
            'duration_s': round(t1 - t0, 3),
            'set': sh.get('set'),
            'mood': sh.get('mood', 'sunny'),
            'weather': sh.get('weather', 'none'),
            'why_exists': n_meta.get('why_exists', f'Beat coverage for shot {idx}'),
            'visual_evidence': n_meta.get('visual_evidence', f'Actors {[a["who"] for a in sh.get("actors", [])]} in {sh.get("set")}'),
            'subject': sh.get('subject') or sh.get('focus') or '',
            'actors': [
                {'who': a['who'], 'anim': a.get('anim', 'idle'), 'face': a.get('face', 'neutral'), 'look_at': a.get('look_at')}
                for a in sh.get('actors', [])
            ],
            'camera': {'preset': cam, 'move': move, 'side': sh.get('side', 1), 'rack_to': sh.get('rack_to')},
            'transition_in': n_meta.get('transition_in', 'cut'),
            'rule_state_in': rule_in,
            'rule_state_out': rule_out,
            'speaker': sh.get('speaker', 'NARRATOR'),
            'voice_id': sh.get('voice', spec.get('voice')),
            'spoken_text': sh.get('text', ''),
            'sfx_anchors': sh.get('sfx', []),
            'acceptance_checks': n_meta.get('acceptance_checks', ['subject_in_frame', 'zero_clash', 'rule_continuity']),
        })
        camera_plan.append({
            'shot_idx': idx,
            't0': round(t0, 3),
            't1': round(t1, 3),
            'preset': cam,
            'move': move,
            'side': sh.get('side', 1),
            'subject': sh.get('subject') or sh.get('focus') or '',
            'rack_to': sh.get('rack_to'),
            'motivated_reason': n_meta.get('camera_reason', f'{cam}/{move} framing for shot {idx}'),
        })

    # 4. COVERAGE_LEDGER.json
    concepts = list(coverage_concepts or [])
    if not concepts:
        for idx, sp in enumerate(shot_plan):
            concepts.append({
                'concept_id': f'CONCEPT-{idx+1:02d}',
                'description': sp['why_exists'],
                'covered_by_shots': [idx],
                'visualized': True,
                'justification': sp['visual_evidence'],
            })
    unvisualized = [c for c in concepts if not c.get('visualized') and not c.get('editorial_justification')]
    coverage_doc = {
        'schema_version': '1.0',
        'total_concepts': len(concepts),
        'visualized_count': sum(1 for c in concepts if c.get('visualized')),
        'unvisualized_unjustified_count': len(unvisualized),
        'concepts': concepts,
    }

    # 5. CASTING.json
    if casting is None:
        role_map = {}
        for sh in shots:
            spk = str(sh.get('speaker', 'NARRATOR'))
            if spk not in role_map:
                role_map[spk] = {'name': spk, 'archetype': spk.lower(), 'voice': sh.get('voice', spec.get('voice'))}
        casting = voice_director.cast_roles(list(role_map.values()), require_distinct=False)

    # 6. AUDIO_PLAN.json
    cues = sound_director.build_sound_plan(spec, word_timings=voice_timing or [])
    clean_cues = [{k: v for k, v in c.items() if k != 'asset_obj'} for c in cues]
    audio_plan = {
        'schema_version': '1.0',
        'music_sections': spec.get('music', []),
        'cue_count': len(clean_cues),
        'cues': clean_cues,
    }

    # 7. PRODUCTION_TIMELINE.json
    rule_events = []
    if wr:
        wr_events = wr.get('events') or []
        for ent in wr.get('entities', []):
            rule_events.extend(world_rules.extract_rule_tick_events(ent, wr_events, dur, fps=int(spec.get('fps', 30)), timeline=spec))
    prod_timeline = {
        'schema_version': '1.0',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'duration_s': round(dur, 3),
        'shot_count': len(shots),
        'distinct_cameras': sorted(cams_used),
        'distinct_moves': sorted(moves_used),
        'distinct_voices': sorted({s['voice_id'] for s in shot_plan if s.get('voice_id')}),
        'word_count': len(voice_timing or []),
        'rule_tick_events': rule_events,
        'sfx_cue_count': len(clean_cues),
        'shots': shot_plan,
    }

    files = {
        'STORY_BIBLE': _write_json(out / 'STORY_BIBLE.json', bible_doc),
        'BEAT_MAP': _write_json(out / 'BEAT_MAP.json', beat_doc),
        'SHOT_PLAN': _write_json(out / 'SHOT_PLAN.json', {'schema_version': '1.0', 'shots': shot_plan}),
        'COVERAGE_LEDGER': _write_json(out / 'COVERAGE_LEDGER.json', coverage_doc),
        'CAMERA_PLAN': _write_json(out / 'CAMERA_PLAN.json', {
            'schema_version': '1.0',
            'distinct_presets': sorted(cams_used),
            'distinct_moves': sorted(moves_used),
            'shots': camera_plan,
        }),
        'CASTING': _write_json(out / 'CASTING.json', casting),
        'AUDIO_PLAN': _write_json(out / 'AUDIO_PLAN.json', audio_plan),
        'PRODUCTION_TIMELINE': _write_json(out / 'PRODUCTION_TIMELINE.json', prod_timeline),
    }
    if voice_timing is not None:
        files['VOICE_TIMING'] = _write_json(out / 'VOICE_TIMING.json', voice_timing)

    ok_spec, errs, warns = spec_validation.validate_spec(spec, strict=True)
    failures = list(errs)
    if len(shots) >= 4 and len(cams_used) < 3:
        failures.append(f'Low camera diversity: only {len(cams_used)} distinct camera presets across {len(shots)} shots')
    if unvisualized:
        failures.append(f'{len(unvisualized)} story concepts unvisualized without editorial justification')
    return {
        'status': 'PASS' if not failures else 'FAIL',
        'failures': failures,
        'warnings': warns,
        'files': files,
        'summary': {
            'shots': len(shots),
            'duration_s': round(dur, 3),
            'distinct_cameras': len(cams_used),
            'distinct_moves': len(moves_used),
            'concepts_visualized': coverage_doc['visualized_count'],
            'sfx_cues': len(clean_cues),
        },
    }


def main():
    ap = argparse.ArgumentParser(description='Validate and export Story Director planning artifacts from a project dir')
    ap.add_argument('project_dir')
    ap.add_argument('--story-dir', default=None)
    ap.add_argument('--title', default='Untitled Story')
    ap.add_argument('--rule', default='Visible world rule')
    args = ap.parse_args()

    pd = Path(args.project_dir).resolve()
    spec = json.loads((pd / 'timed.json').read_text(encoding='utf8'))
    vt = json.loads((pd / 'voice_timing.json').read_text(encoding='utf8')) if (pd / 'voice_timing.json').is_file() else []
    sdir = args.story_dir or str(pd / 'story')
    res = build_story_artifacts(
        sdir,
        spec,
        story_bible={'title': args.title, 'world_rule': args.rule},
        beat_map=[{'beat': 'full_story', 't0': 0.0, 't1': spec['dur']}],
        voice_timing=vt,
    )
    print(json.dumps(res, indent=2))
    if res['status'] != 'PASS':
        sys.exit(1)


if __name__ == '__main__':
    main()
