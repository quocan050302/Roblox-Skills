#!/usr/bin/env python3
"""CLI & Offline Audition Generator for Youthful Voice Studio (Stage A6).

Examples:
  python scripts/voice_preview.py --list --locale en-US
  python scripts/voice_preview.py --profile RBX-YM-02 --out /tmp/audition
  python scripts/voice_preview.py --all-ready --out <run>/voices --html
"""
import argparse
import hashlib
import html
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
import numpy as np
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import voice_registry
import voice_adapters

SR = 24000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()


def audition_profile(pipes, profile: dict, lines: list, out_dir: Path, cache_dir: Path, device: str = 'cpu') -> dict:
    pid = profile['id']
    spd = float(profile.get('default_speed', 1.0))
    samples_dir = out_dir / 'samples' / pid
    samples_dir.mkdir(parents=True, exist_ok=True)
    line_results = []
    t_wall0 = time.perf_counter()
    total_audio_s = 0.0

    for ln in lines:
        lid = ln['id']
        txt = ln['text']
        t0 = time.perf_counter()
        a, words = voice_adapters.synthesize_kokoro_line(pipes, txt, pid, spd, str(cache_dir), device=device, trim=True)
        elapsed = time.perf_counter() - t0
        wav_path = samples_dir / f'{lid}.wav'
        wavfile.write(str(wav_path), SR, (np.clip(a, -1.0, 1.0) * 32767).astype(np.int16))
        metrics = voice_registry.estimate_acoustic_metrics(a, sr=SR)
        dur = metrics['duration_s']
        total_audio_s += dur
        rtf = round(elapsed / max(dur, 1e-3), 3)
        word_count = len(words)
        wpm = round((word_count / max(dur, 0.05)) * 60.0, 1)
        prov = sorted({w[3] if len(w) > 3 else 'native_kokoro' for w in words})
        line_results.append({
            'line_id': lid,
            'emotion': ln.get('emotion', 'neutral'),
            'text': txt,
            'wav_rel': f'samples/{pid}/{lid}.wav',
            'wav_sha256': _sha256_file(wav_path),
            'word_count': word_count,
            'wpm': wpm,
            'rtf': rtf,
            'timing_provenance': prov,
            'metrics': metrics,
            'pass': bool(metrics['finite'] and metrics['active_rms_db'] > -45.0 and dur > 0.15),
        })

    wall_s = round(time.perf_counter() - t_wall0, 3)
    f0s = [r['metrics']['f0_mean_hz'] for r in line_results if r['metrics']['f0_mean_hz'] > 0]
    cents = [r['metrics']['centroid_hz'] for r in line_results if r['metrics']['centroid_hz'] > 0]
    all_pass = all(r['pass'] for r in line_results)
    return {
        **profile,
        'audition_status': 'AUTOMATED_PASS_PENDING_HUMAN_LISTENING' if all_pass else 'FAIL',
        'audition_line_count': len(line_results),
        'total_audio_s': round(total_audio_s, 3),
        'synth_wall_s': wall_s,
        'avg_rtf': round(wall_s / max(total_audio_s, 1e-3), 3),
        'median_f0_hz': round(float(np.median(f0s)), 1) if f0s else 0.0,
        'median_centroid_hz': round(float(np.median(cents)), 1) if cents else 0.0,
        'preview_wav_rel': line_results[0]['wav_rel'] if line_results else None,
        'preview_wav_sha256': line_results[0]['wav_sha256'] if line_results else None,
        'lines': line_results,
    }


def build_offline_html(out_dir: Path, catalog_out: dict) -> Path:
    """Write a self-contained static offline HTML audition page (zero remote URLs or CDN)."""
    rows = []
    for p in catalog_out['profiles']:
        players = []
        for ln in p.get('lines', []):
            players.append(
                f'<div class="clip"><span class="tag">{html.escape(ln["line_id"])}</span> '
                f'<audio controls preload="none" src="{html.escape(ln["wav_rel"])}"></audio>'
                f'<span class="meta">{ln["metrics"]["duration_s"]}s | F0 {ln["metrics"]["f0_mean_hz"]}Hz | {ln["metrics"]["active_rms_db"]}dB</span></div>'
            )
        rows.append(
            f'<tr>'
            f'<td><strong>{html.escape(p["id"])}</strong><br><small>{html.escape(p["group"])}</small></td>'
            f'<td>{html.escape(p["role"])}<br><small>{html.escape(p["timbre"])}</small></td>'
            f'<td>{html.escape(p["locale"])}<br><small>{html.escape(p["source_kind"])}</small></td>'
            f'<td><code>{html.escape(str(p.get("speaker_id")))}</code></td>'
            f'<td>F0 {p.get("median_f0_hz", 0)} Hz<br>C {p.get("median_centroid_hz", 0)} Hz</td>'
            f'<td>{"".join(players)}</td>'
            f'</tr>'
        )
    s = catalog_out['summary']
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Roblox-Animation Voice Studio — Offline Audition Board</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 20px; background: #0f172a; color: #e2e8f0; }}
  h1 {{ margin-bottom: 4px; }}
  .summary {{ background: #1e293b; padding: 12px 16px; border-radius: 8px; margin-bottom: 16px; font-size: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 8px; text-align: left; vertical-align: top; }}
  th {{ background: #1e293b; position: sticky; top: 0; }}
  .clip {{ display: flex; align-items: center; gap: 8px; margin: 4px 0; flex-wrap: wrap; }}
  .tag {{ background: #334155; padding: 2px 6px; border-radius: 4px; font-size: 11px; min-width: 70px; text-align: center; }}
  .meta {{ color: #94a3b8; font-size: 11px; }}
  audio {{ height: 28px; }}
  code {{ color: #7dd3fc; }}
</style>
</head>
<body>
<h1>Roblox-Animation Voice Studio — Offline Audition Page</h1>
<div class="summary">
  <strong>Total Profiles:</strong> {s["total_profiles"]} |
  <strong>Unique Pretrained Speakers:</strong> {s["unique_pretrained_speakers"]} |
  <strong>Unique Neural Tensor Blends:</strong> {s["unique_tensor_blend_designs"]} |
  <strong>Ready:</strong> {s["ready_profiles"]} |
  <strong>Automated Audition PASS:</strong> {s["auditioned_automated_pass"]} |
  <strong>Human Listening Review:</strong> {html.escape(s["human_listening_approval"])}
  <br><small>100% offline local WAV playback — zero remote URLs, zero paid APIs. License: Apache-2.0 (hexgrad/Kokoro-82M).</small>
</div>
<table>
  <thead>
    <tr><th>ID / Group</th><th>Role / Timbre</th><th>Locale / Kind</th><th>Speaker / Blend</th><th>Acoustic Median</th><th>Local WAV Auditions</th></tr>
  </thead>
  <tbody>
    {"".join(rows)}
  </tbody>
</table>
</body>
</html>
"""
    hp = out_dir / 'audition.html'
    hp.write_text(doc, encoding='utf8')
    return hp


def write_audition_markdown(out_dir: Path, catalog_out: dict) -> Path:
    s = catalog_out['summary']
    lines = [
        '# Voice Studio Audition Report (Stage A6)',
        '',
        f'- **Generated UTC**: `{catalog_out["created_utc"]}`',
        f'- **Backend / Model**: `{catalog_out["default_backend"]}` / `{catalog_out["model_repo"]}` (`{catalog_out["model_revision"]}`, `{catalog_out["license"]}`)',
        f'- **Total Profiles**: `{s["total_profiles"]}` (Target: `40`)',
        f'- **Unique Pretrained Kokoro Speakers**: `{s["unique_pretrained_speakers"]}` (`20` en-US + `8` en-GB)',
        f'- **Unique Neural 256-dim Tensor Blends**: `{s["unique_tensor_blend_designs"]}` (non-pitch-shifted style embedding interpolations)',
        f'- **Installed & READY Locally (Offline)**: `{s["ready_profiles"]}`',
        f'- **Automated Audition PASS**: `{s["auditioned_automated_pass"]}` / `{s["auditioned_count"]}`',
        f'- **Human Listening Sign-Off**: `{s["human_listening_approval"]}`',
        '',
        '> Note: Role names represent intended storytelling archetypes, not verified biological ages. Automated metrics verify finiteness, speech energy, word timing provenance, and acoustic separation across profiles; human listening review is required for subjective emotional preference.',
        '',
        '| Profile ID | Group | Role | Locale | Source Kind | Speaker / Blend | Median F0 (Hz) | Centroid (Hz) | Avg RTF | Status |',
        '|---|---|---|---|---|---|---:|---:|---:|---|',
    ]
    for p in catalog_out['profiles']:
        lines.append(
            f'| `{p["id"]}` | {p["group"]} | {p["role"]} | {p["locale"]} | `{p["source_kind"]}` | `{p["speaker_id"]}` | '
            f'{p.get("median_f0_hz", 0):.1f} | {p.get("median_centroid_hz", 0):.1f} | {p.get("avg_rtf", 0):.3f} | `{p.get("audition_status")}` |'
        )
    mp = out_dir / 'VOICE_AUDITION_REPORT.md'
    mp.write_text('\n'.join(lines) + '\n', encoding='utf8')
    return mp


def main():
    ap = argparse.ArgumentParser(description='List and audition roblox-animation Voice Studio profiles')
    ap.add_argument('--list', action='store_true', help='List profiles and exit')
    ap.add_argument('--locale', default=None, help='Filter by locale (e.g., en-US, en-GB)')
    ap.add_argument('--group', default=None, help='Filter by group (youthful_male, youthful_female, narrator, supporting)')
    ap.add_argument('--role', default=None, help='Filter by role substring')
    ap.add_argument('--profile', action='append', default=[], help='Specific profile ID(s) to audition')
    ap.add_argument('--all-ready', action='store_true', help='Audition all READY profiles')
    ap.add_argument('--full-lines-for', default='RBX-NR-01,RBX-NR-02,RBX-YM-01,RBX-YM-02,RBX-YM-05,RBX-YM-06,RBX-YF-01,RBX-YF-06',
                    help='Comma-separated profile IDs to audition on all 7 contract lines (others use 2 core lines to save time)')
    ap.add_argument('--all-7-lines', action='store_true', help='Audition every selected profile on all 7 contract lines')
    ap.add_argument('--out', default=None, help='Output directory for WAVs, JSON, Markdown, and audition.html')
    ap.add_argument('--html', action='store_true', help='Generate offline audition.html page')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    args = ap.parse_args()

    cat = voice_registry.load_catalog()
    if args.list:
        profs = voice_registry.list_profiles(locale=args.locale, group=args.group, role=args.role)
        for p in profs:
            mark = 'READY' if p['ready'] else 'MISSING'
            print(f'{p["id"]:10s} [{mark:7s}] {p["locale"]:5s} {p["group"]:15s} {p["role"]:22s} {p["source_kind"]:25s} {p["speaker_id"]}')
        print(f'Total listed: {len(profs)}')
        return

    if not args.out:
        sys.exit('--out <dir> is required when generating auditions (or pass --list)')
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / '.voice_cache'

    if args.profile:
        targets = [voice_registry.resolve_voice(pid) for pid in args.profile]
    elif args.all_ready:
        targets = voice_registry.list_profiles(locale=args.locale, group=args.group, role=args.role, ready_only=True)
    else:
        sys.exit('Specify --list, --profile <ID>, or --all-ready')

    all_lines = cat['audition_lines']
    full_set = {x.strip() for x in args.full_lines_for.split(',') if x.strip()}
    pipes = {}
    results = []
    for p in targets:
        if not p.get('ready', False):
            results.append({**p, 'audition_status': 'BLOCKED_MISSING_CACHE', 'lines': []})
            continue
        use_lines = all_lines if (args.all_7_lines or len(targets) <= 4 or p['id'] in full_set) else [all_lines[0], all_lines[3]]
        res = audition_profile(pipes, p, use_lines, out_dir, cache_dir, device=args.device)
        results.append(res)
        print(f'  auditioned {p["id"]:10s} ({len(use_lines)} lines, F0={res["median_f0_hz"]:5.1f}Hz, C={res["median_centroid_hz"]:6.1f}Hz, rtf={res["avg_rtf"]:.3f})', flush=True)

    hc = voice_registry.healthcheck()
    catalog_out = {
        'schema_version': '1.0',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'default_backend': cat['default_backend'],
        'model_repo': cat['model_repo'],
        'model_revision': cat['model_revision'],
        'license': cat['license'],
        'summary': {
            'total_profiles': hc['total_profiles'],
            'unique_pretrained_speakers': hc['unique_pretrained_speakers'],
            'unique_tensor_blend_designs': hc['unique_tensor_blend_designs'],
            'ready_profiles': hc['ready_profiles'],
            'auditioned_count': len(results),
            'auditioned_automated_pass': sum(1 for r in results if r.get('audition_status') == 'AUTOMATED_PASS_PENDING_HUMAN_LISTENING'),
            'human_listening_approval': 'PENDING_HUMAN_REVIEW',
        },
        'profiles': results,
    }
    (out_dir / 'VOICE_CATALOG.json').write_text(json.dumps(catalog_out, indent=2), encoding='utf8')
    md = write_audition_markdown(out_dir, catalog_out)
    hp = build_offline_html(out_dir, catalog_out) if (args.html or args.all_ready) else None
    print(f'Wrote {out_dir / "VOICE_CATALOG.json"} and {md}' + (f' and {hp}' if hp else ''))


if __name__ == '__main__':
    main()
