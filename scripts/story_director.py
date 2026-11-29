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
                'visible': bool(st_in.get('present') and not st_in.get('dissolved')),
                'label': world_rules.format_rule_display(st_in),
                'dissolving': bool(st_in.get('dissolved')),
            }
            rule_out[ent['id']] = {
                'visible': bool(st_out.get('present') and not st_out.get('dissolved')),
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


def build_story_event_timeline(
    spec: Dict[str, Any],
    voice_timing: Optional[List[Dict[str, Any]]] = None,
    world_rule_qa: Optional[Dict[str, Any]] = None,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build explicit STORY_EVENT_TIMELINE.json separating rule state from viewer knowledge.

    Records milestones: world_rule_setup, conflict, crisis_start, zero, survival_reveal,
    meaning_reveal, end — with causal chain, visual proof, and measured speech anchors.
    """
    fps = int(spec.get('fps', 30))
    dur = float(spec.get('dur', 0.0))
    shots = spec.get('shots') or []
    se = spec.get('story_events') or {}
    wr_qa = world_rule_qa
    if wr_qa is None and (spec.get('world_rules') or {}).get('entities'):
        _, _, wr_qa = world_rules.validate_countdown_schedule(spec, fps=fps)

    def _resolve_milestone(key: str, fallback_t: Optional[float] = None) -> Dict[str, Any]:
        cfg = se.get(key)
        if isinstance(cfg, dict):
            anchor = cfg.get('anchor')
            t_s = world_rules.resolve_event_time(anchor, spec) if anchor is not None else float(cfg.get('t_s', fallback_t or 0.0))
            fr = int(round(t_s * fps))
            return {
                'milestone': key,
                't_s': round(t_s, 4),
                'frame': fr,
                'rule_state': cfg.get('rule_state', ''),
                'viewer_learns': cfg.get('viewer_learns', ''),
                'causal_link': cfg.get('causal_link', ''),
                'visual_proof': cfg.get('visual_proof', ''),
            }
        t_s = float(fallback_t or 0.0)
        return {
            'milestone': key,
            't_s': round(t_s, 4),
            'frame': int(round(t_s * fps)),
            'rule_state': '',
            'viewer_learns': '',
            'causal_link': '',
            'visual_proof': '',
        }

    # Auto-derive crisis_start / zero from world_rules QA if not explicitly authored
    auto_t = None
    auto_z = None
    for einfo in ((wr_qa or {}).get('entities') or {}).values():
        if einfo.get('crisis_start_s') is not None:
            auto_t = float(einfo['crisis_start_s'])
        if einfo.get('zero_s') is not None:
            auto_z = float(einfo['zero_s'])

    word_ends: List[float] = []
    for w in (voice_timing or []):
        if isinstance(w, dict):
            val = w.get('end', w.get('t1', w.get('speech_end')))
            if val is not None:
                word_ends.append(float(val))
        elif isinstance(w, (list, tuple)) and len(w) >= 3:
            word_ends.append(float(w[2]))
    last_word_end = max(word_ends, default=dur)
    milestones = {
        'world_rule_setup': _resolve_milestone('world_rule_setup', 0.0),
        'conflict': _resolve_milestone('conflict', shots[1]['t0'] if len(shots) > 1 else 0.0),
        'crisis_start': _resolve_milestone('crisis_start', auto_t if auto_t is not None else dur * 0.5),
        'zero': _resolve_milestone('zero', auto_z if auto_z is not None else dur * 0.8),
        'survival_reveal': _resolve_milestone('survival_reveal', (auto_z + 0.10) if auto_z is not None else dur * 0.82),
        'meaning_reveal': _resolve_milestone('meaning_reveal', shots[-1]['t0'] if shots else dur * 0.9),
        'end': _resolve_milestone('end', dur),
    }

    # Check causal ordering: setup <= conflict <= crisis_start < zero <= survival_reveal <= meaning_reveal <= end
    order_errors = []
    if milestones['crisis_start']['t_s'] >= milestones['zero']['t_s'] and auto_z is not None:
        order_errors.append(f"crisis_start ({milestones['crisis_start']['t_s']}s) >= zero ({milestones['zero']['t_s']}s)")
    if milestones['survival_reveal']['t_s'] < milestones['zero']['t_s'] - 1e-4:
        order_errors.append(f"Early reveal: survival_reveal ({milestones['survival_reveal']['t_s']}s) precedes zero ({milestones['zero']['t_s']}s)")
    if milestones['meaning_reveal']['t_s'] < milestones['survival_reveal']['t_s'] - 1e-4:
        order_errors.append(f"meaning_reveal ({milestones['meaning_reveal']['t_s']}s) precedes survival_reveal ({milestones['survival_reveal']['t_s']}s)")

    doc = {
        'schema_version': '1.0',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'fps': fps,
        'duration_s': round(dur, 4),
        'last_word_end_s': round(last_word_end, 4),
        'post_last_word_tail_s': round(max(0.0, dur - last_word_end), 4),
        'post_zero_duration_s': round(max(0.0, dur - milestones['zero']['t_s']), 4),
        'causal_order_ok': len(order_errors) == 0,
        'order_errors': order_errors,
        'milestones': milestones,
    }
    if out_path:
        _write_json(Path(out_path), doc)
    return doc


def compile_edit_timeline(
    spec: Dict[str, Any],
    beat_map: Optional[Dict[str, Any]] = None,
    max_shift_frames: int = 2,
    out_dir: Optional[Path] = None,
    audio_plan: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build single-source integer-frame EventTimeline + beat-alignment report (R2.A7 + R2.A4.R1).

    Consumes actual resolved beatmap from `audio_plan` (including `src_offset_s` projection) or
    `beat_map` before compile. Dialogue utterances, `frame_locked_shots`, and world-rule countdown
    windows are strictly protected; flexible non-protected accents report exact before/after,
    executed frame index, nearest beat, and skip reason.
    """
    import csv as _csv
    import beat_analyzer

    fps = int(spec.get('fps', 30))
    dur = float(spec.get('dur', 0.0))
    total_frames = int(round(dur * fps))

    # Load beats from frozen audio_plan (timeline-projected with src_offset_s!) or beat_map
    plan = audio_plan
    if plan is None and out_dir is not None and (Path(out_dir) / 'AUDIO_PLAN.json').is_file():
        try:
            plan = json.loads((Path(out_dir) / 'AUDIO_PLAN.json').read_text(encoding='utf8'))
        except Exception:
            plan = None

    if plan and (plan.get('timeline_beats_s') or plan.get('timeline_strong_beats_s')):
        beats_s = list(plan.get('timeline_beats_s') or [])
        strong_s = list(plan.get('timeline_strong_beats_s') or beats_s)
        music_bpm = next((s.get('detected_bpm') for s in (plan.get('music_segments') or []) if s.get('detected_bpm')), None)
        music_conf = next((s.get('bpm_confidence') for s in (plan.get('music_segments') or []) if s.get('bpm_confidence') is not None), None)
        plan_sha = plan.get('plan_sha256')
    else:
        beats_s = list((beat_map or {}).get('beats_s') or [])
        strong_s = list((beat_map or {}).get('strong_beats_s') or beats_s)
        music_bpm = (beat_map or {}).get('bpm')
        music_conf = (beat_map or {}).get('tempo_confidence')
        plan_sha = None

    # Build protected intervals (speech shots + frame-locked shots + active countdown crisis windows)
    raw_locked = spec.get('frame_locked_shots')
    if raw_locked is True:
        locked_shots = set(range(len(spec.get('shots') or [])))
    elif isinstance(raw_locked, (list, tuple, set)):
        locked_shots = set(int(i) for i in raw_locked)
    else:
        locked_shots = set()
    protected: List[Tuple[float, float]] = []
    for idx, sh in enumerate(spec.get('shots') or []):
        t0, t1 = float(sh['t0']), float(sh['t1'])
        if sh.get('text') or idx in locked_shots or sh.get('exact_dur'):
            protected.append((t0, t1))
    wr = spec.get('world_rules') or {}
    for ev in (wr.get('events') or []):
        if ev.get('transition') == 'start_countdown' or ev.get('action') == 'start_countdown':
            ct0 = world_rules.resolve_event_time(ev['anchor'], spec) if 'anchor' in ev else float(ev.get('t', 0.0))
            cdur = float(ev.get('value') or 10.0)
            protected.append((ct0 - 0.05, ct0 + cdur + 0.25))

    shot_rows = []
    align_rows = []
    for idx, sh in enumerate(spec.get('shots') or []):
        t0, t1 = float(sh['t0']), float(sh['t1'])
        f0, f1 = int(round(t0 * fps)), int(round(t1 * fps))
        is_locked = (idx == 0) or (idx in locked_shots) or bool(sh.get('exact_dur')) or any(lo - 0.02 <= t0 <= hi + 0.02 for lo, hi in protected if lo > 0)
        if is_locked:
            nearest = min(beats_s, key=lambda b: abs(b - t0)) if beats_s else None
            off_fr = round((t0 - nearest) * fps, 2) if nearest is not None else None
            snap = {'orig_t': round(t0, 4), 'final_t': round(t0, 4), 'shift_frames': 0, 'snapped': False, 'reason': 'protected_speech_or_rule_anchor'}
        else:
            snap = beat_analyzer.snap_accent_with_constraints(
                t0, strong_s or beats_s, fps=fps, max_shift_frames=max_shift_frames, protected_intervals=protected
            )
            nearest = min(beats_s, key=lambda b: abs(b - t0)) if beats_s else None
            off_fr = round((t0 - nearest) * fps, 2) if nearest is not None else None
        shot_rows.append({
            'shot_id': f'S{idx:02d}',
            'shot_idx': idx,
            'frame_start': f0,
            'frame_end': f1,
            't0_s': round(t0, 4),
            't1_s': round(t1, 4),
            'duration_frames': max(1, f1 - f0),
            'set': sh.get('set'),
            'cam': sh.get('cam', 'ms'),
            'move': sh.get('move', 'lock'),
            'mood': sh.get('mood', 'sunny'),
            'speaker': sh.get('speaker', ''),
            'voice_id': sh.get('voice', ''),
            'text': sh.get('text', ''),
            'nearest_beat_s': round(nearest, 4) if nearest is not None else None,
            'beat_offset_frames': off_fr,
            'beat_within_2f': bool(off_fr is not None and abs(off_fr) <= max_shift_frames),
            'cut_reason': sh.get('cut_reason', f'Advance beat {idx}'),
            'intentional_hold': bool(sh.get('intentional_hold', False)),
        })
        align_rows.append({
            'event_id': f'CUT-S{idx:02d}',
            'kind': 'shot_cut',
            'time_s': round(t0, 4),
            'frame': f0,
            'nearest_beat_s': round(nearest, 4) if nearest is not None else '',
            'offset_frames': off_fr if off_fr is not None else '',
            'within_2f': bool(off_fr is not None and abs(off_fr) <= max_shift_frames),
            'snapped_candidate_s': snap.get('final_t'),
            'reason': snap.get('reason'),
        })

    # Trace world-rule state at every shot boundary and tick event
    wr = spec.get('world_rules') or {}
    rule_trace = {}
    for ent in wr.get('entities') or []:
        eid = str(ent['id'])
        ticks = world_rules.extract_rule_tick_events(ent, wr.get('events') or [], dur, fps=fps, timeline=spec)
        ever_visible = False
        labels_seen = []
        for f in range(0, max(1, total_frames), max(1, fps // 6)):
            st = world_rules.evaluate_rule_entity(ent, wr.get('events') or [], f / fps, timeline=spec)
            lbl = world_rules.format_rule_display(st)
            if lbl is not None:
                ever_visible = True
                if not labels_seen or labels_seen[-1] != lbl:
                    labels_seen.append(lbl)
        rule_trace[eid] = {
            'mode': ent.get('mode'),
            'present_initial': bool(ent.get('present', True)),
            'ever_visible': ever_visible,
            'labels_sequence': labels_seen,
            'tick_events': ticks,
        }
        for tk in ticks:
            tt = float(tk['t'])
            nb = min(beats_s, key=lambda b: abs(b - tt)) if beats_s else None
            ofr = round((tt - nb) * fps, 2) if nb is not None else None
            align_rows.append({
                'event_id': f'RULE-{eid}-f{tk["frame"]}',
                'kind': f'rule_{tk["event"]}',
                'time_s': round(tt, 4),
                'frame': int(tk['frame']),
                'nearest_beat_s': round(nb, 4) if nb is not None else '',
                'offset_frames': ofr if ofr is not None else '',
                'within_2f': bool(ofr is not None and abs(ofr) <= max_shift_frames),
                'snapped_candidate_s': round(tt, 4),
                'reason': 'rule_clock_protected',
            })

    timeline_doc = {
        'schema_version': '2.0',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'fps': fps,
        'duration_s': round(dur, 4),
        'total_frames': total_frames,
        'style': spec.get('style', 'ROBLOX_BLOX_V1'),
        'audio_plan_sha256': plan_sha,
        'music_bpm': music_bpm,
        'music_tempo_confidence': music_conf,
        'shots': shot_rows,
        'rule_state_trace': rule_trace,
        'beat_alignment_summary': {
            'total_events': len(align_rows),
            'events_within_2f': sum(1 for r in align_rows if r['within_2f']),
        },
    }
    if out_dir:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        _write_json(od / 'EDIT_TIMELINE.json', timeline_doc)
        _write_json(od / 'SHOT_INTENTS.json', {'schema_version': '2.0', 'shots': shot_rows})
        _write_json(od / 'RULE_STATE_TRACE.json', {'schema_version': '2.0', 'entities': rule_trace})
        _write_json(od / 'CHARACTER_REGISTRY.json', {
            'schema_version': '2.0',
            'style': spec.get('style', 'ROBLOX_BLOX_V1'),
            'cast': spec.get('cast') or {},
        })
        with (od / 'BEAT_ALIGNMENT_REPORT.csv').open('w', encoding='utf8', newline='') as fh:
            w = _csv.DictWriter(fh, fieldnames=['event_id', 'kind', 'time_s', 'frame', 'nearest_beat_s', 'offset_frames', 'within_2f', 'snapped_candidate_s', 'reason'])
            w.writeheader()
            w.writerows(align_rows)
    return timeline_doc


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
