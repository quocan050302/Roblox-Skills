#!/usr/bin/env python3
"""Reusable Opt-In Dynamic Captions Module (`rbx_dynamic_story`) for `roblox-animation`.

Global default remains captions OFF across all projects unless explicitly enabled via
project spec (`captions: True`), CLI (`--captions`), or env (`BLOX_CAPTIONS=1`).

Design guarantees for `rbx_dynamic_story`:
  - Uses bundled SIL OFL `LilitaOne-Regular.ttf` (redistributable, clean Roblox-friendly bold display)
  - Natural context-aware 2-3 word phrase groups respecting sentence/clause punctuation,
    shot boundaries, speaker switches, and pauses (never leaks metadata speaker names)
  - Restrained keyword highlighting (gold yellow / alert red for configured story keywords only;
    preserves natural sentence casing, no all-caps spam, no bouncing/strobing/karaoke jitter)
  - Gentle 6% micro-pop over first 3 frames (0.10s) of a phrase, then rock-steady legible text
  - Safe-zone layout for both 9:16 (lower-middle above Shorts/Reels UI, below faces/timers) and 16:9,
    scaling cleanly across preview (540x960) and full production (1080x1920 / 1920x1080)
  - Exports `CAPTION_CUES.json` and `CAPTION_QA.csv` with exact transcript, timestamps, pixel
    bounding boxes, safe-zone / timer / head overlap flags, word coverage, and timing provenance.
"""
import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DEFAULT_FONT = HERE.parent / 'assets' / 'brand' / 'fonts' / 'LilitaOne-Regular.ttf'

DEFAULT_KEYWORDS = {'timer', 'zero', 'death', 'alone', 'change'}
DEFAULT_ALERT_KEYWORDS = {'death', 'zero', 'red', 'freak', 'disappear', 'ten'}

SPEAKER_META_RE = re.compile(r'^\s*\[[A-Z0-9_ -]+\]\s*:?\s*$')


def _norm_kw(word: str) -> str:
    return re.sub(r"[^a-z0-9']", '', str(word or '').lower())


def load_word_items(project_dir: str) -> Tuple[List[Dict[str, Any]], str]:
    """Load word timings preferring speaker-aware `voice_timing.json`, falling back to `words.json`."""
    d = Path(project_dir)
    vt_p = d / 'voice_timing.json'
    if vt_p.is_file():
        raw = json.loads(vt_p.read_text(encoding='utf8'))
        items = []
        provs = set()
        for it in raw:
            w = str(it.get('word', '')).strip()
            if not w or SPEAKER_META_RE.match(w):
                continue
            s = float(it.get('start', 0.0))
            e = max(s + 0.02, float(it.get('end', s + 0.05)))
            prov = str(it.get('provenance', 'native_kokoro'))
            provs.add(prov)
            items.append({
                'word': w,
                'start': round(s, 4),
                'end': round(e, 4),
                'shot_idx': int(it.get('shot_idx', -1)),
                'speaker': str(it.get('speaker', '')),
                'provenance': prov,
            })
        prov_str = '+'.join(sorted(provs)) if provs else 'unknown'
        return items, prov_str

    w_p = d / 'words.json'
    if not w_p.is_file():
        return [], 'missing'
    raw = json.loads(w_p.read_text(encoding='utf8'))
    is_kokoro = (d / '.voice_kokoro').is_file()
    default_prov = 'native_kokoro' if is_kokoro else 'custom_user'
    items = []
    for it in raw:
        if isinstance(it, dict):
            w = str(it.get('word', it.get('w', ''))).strip()
            s = float(it.get('start', it.get('s', 0.0)))
            e = max(s + 0.02, float(it.get('end', it.get('e', s + 0.05))))
            prov = str(it.get('provenance', default_prov))
        else:
            w = str(it[0]).strip()
            s = float(it[1])
            e = max(s + 0.02, float(it[2]))
            prov = str(it[3]) if len(it) > 3 else default_prov
        if not w or SPEAKER_META_RE.match(w):
            continue
        items.append({
            'word': w,
            'start': round(s, 4),
            'end': round(e, 4),
            'shot_idx': -1,
            'speaker': '',
            'provenance': prov,
        })
    return items, default_prov


def _has_hard_break(word: str) -> bool:
    return bool(re.search(r'[.!?—]$', word.strip()))


def _has_soft_break(word: str) -> bool:
    return bool(re.search(r'[,;:]$', word.strip()))


def build_caption_cues(
    word_items: List[Dict[str, Any]],
    spec: Optional[Dict[str, Any]] = None,
    max_words_per_cue: int = 3,
    max_chars_per_cue: int = 24,
    pause_split_s: float = 0.28,
) -> List[Dict[str, Any]]:
    """Group measured word timings into context-aware 2-3 word dynamic caption cues.

    Never invents spoken words, never leaks speaker metadata tags, never overlaps cues,
    and never displays a phrase before its first measured word onset.
    """
    spec = spec or {}
    dur = float(spec.get('dur', 0.0))
    kw_set = {_norm_kw(k) for k in (spec.get('caption_keywords') or DEFAULT_KEYWORDS)}
    alert_set = {_norm_kw(k) for k in (spec.get('caption_alert_keywords') or DEFAULT_ALERT_KEYWORDS)}

    if not word_items:
        return []

    # Sort stably by start time and enforce monotonicity
    ordered = sorted(word_items, key=lambda x: (float(x['start']), float(x['end'])))

    groups: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []

    def _flush():
        nonlocal cur
        if cur:
            groups.append(cur)
            cur = []

    for idx, item in enumerate(ordered):
        w = item['word'].strip()
        if not w or SPEAKER_META_RE.match(w):
            continue
        if cur:
            prev = cur[-1]
            gap = float(item['start']) - float(prev['end'])
            same_shot = (item.get('shot_idx', -1) == prev.get('shot_idx', -1))
            same_spk = (item.get('speaker', '') == prev.get('speaker', ''))
            cur_text_len = sum(len(x['word']) + 1 for x in cur) + len(w)
            if (
                not same_shot
                or not same_spk
                or gap > pause_split_s
                or _has_hard_break(prev['word'])
                or (_has_soft_break(prev['word']) and len(cur) >= 2)
                or len(cur) >= max_words_per_cue
                or cur_text_len > max_chars_per_cue
            ):
                _flush()
        cur.append(item)
        if _has_hard_break(w):
            _flush()
    _flush()

    # Post-pass: avoid orphan 1-word tail when previous group in SAME shot/speaker has 3 words
    # and no punctuation break, splitting 3+1 -> 2+2 for cleaner phrasing!
    balanced: List[List[Dict[str, Any]]] = []
    for g in groups:
        if (
            len(g) == 1
            and balanced
            and len(balanced[-1]) == 3
            and balanced[-1][-1].get('shot_idx', -1) == g[0].get('shot_idx', -1)
            and balanced[-1][-1].get('speaker', '') == g[0].get('speaker', '')
            and not _has_hard_break(balanced[-1][-1]['word'])
            and not _has_soft_break(balanced[-1][-1]['word'])
            and (float(g[0]['start']) - float(balanced[-1][-1]['end'])) <= pause_split_s
        ):
            moved = balanced[-1].pop()
            balanced.append([moved, g[0]])
        else:
            balanced.append(g)

    cues: List[Dict[str, Any]] = []
    for ci, grp in enumerate(balanced):
        t0 = float(grp[0]['start'])
        t1_raw = float(grp[-1]['end']) + 0.14  # gentle 140ms read linger
        if ci + 1 < len(balanced):
            nxt_t0 = float(balanced[ci + 1][0]['start'])
            t1 = min(t1_raw, max(t0 + 0.04, nxt_t0 - 0.005))
        else:
            t1 = min(t1_raw, dur) if dur > 0 else t1_raw
        if dur > 0:
            t1 = min(t1, dur)
        t1 = max(t0 + 0.04, t1)

        tokens = []
        for x in grp:
            nk = _norm_kw(x['word'])
            if nk in alert_set:
                hl = 'alert'
            elif nk in kw_set:
                hl = 'accent'
            else:
                hl = 'normal'
            tokens.append({
                'word': x['word'],
                'start': round(float(x['start']), 4),
                'end': round(float(x['end']), 4),
                'highlight': hl,
            })
        provs = sorted({x.get('provenance', 'unknown') for x in grp})
        cues.append({
            'cue_id': f'CAP-{ci + 1:03d}',
            'index': ci,
            'text': ' '.join(x['word'] for x in grp),
            'start_s': round(t0, 4),
            'end_s': round(t1, 4),
            'shot_idx': int(grp[0].get('shot_idx', -1)),
            'speaker': str(grp[0].get('speaker', '')),
            'word_count': len(grp),
            'timing_provenance': '+'.join(provs),
            'tokens': tokens,
        })
    return cues


_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def _load_font(size: int, font_path: Optional[str] = None) -> ImageFont.FreeTypeFont:
    fp = font_path or str(DEFAULT_FONT)
    sz = max(12, int(size))
    key = (fp, sz)
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached
    if os.path.isfile(fp):
        fnt = ImageFont.truetype(fp, sz)
    else:
        fnt = ImageFont.load_default()
    if len(_FONT_CACHE) > 256:
        _FONT_CACHE.clear()
    _FONT_CACHE[key] = fnt
    return fnt


def _wrap_tokens(tokens: List[Dict[str, Any]], font: ImageFont.FreeTypeFont, max_w: float) -> List[List[Dict[str, Any]]]:
    """Fit tokens onto 1 line when possible, else balanced 2 lines (never >2 lines)."""
    full = ' '.join(t['word'] for t in tokens)
    if font.getlength(full) <= max_w or len(tokens) <= 1:
        return [tokens]
    best_split = 1
    best_cost = 1e9
    for k in range(1, len(tokens)):
        l1 = ' '.join(t['word'] for t in tokens[:k])
        l2 = ' '.join(t['word'] for t in tokens[k:])
        w1, w2 = font.getlength(l1), font.getlength(l2)
        over = max(0.0, w1 - max_w) * 10.0 + max(0.0, w2 - max_w) * 10.0
        cost = over + abs(w1 - w2)
        if cost < best_cost:
            best_cost = cost
            best_split = k
    return [tokens[:best_split], tokens[best_split:]]


def safe_zone_rect(width: int, height: int) -> Tuple[int, int, int, int]:
    """Safe pixel rectangle [x0, y0, x1, y1] avoiding Shorts/TikTok bottom/side UI & top timer band."""
    if width > height:  # 16:9 landscape
        return (int(0.08 * width), int(0.70 * height), int(0.92 * width), int(0.94 * height))
    # 9:16 vertical: lower-middle safe zone cleanly below faces/timers and above bottom Shorts chrome
    return (int(0.06 * width), int(0.62 * height), int(0.94 * width), int(0.835 * height))


def resolve_caption_layout(
    cue: Dict[str, Any],
    width: int,
    height: int,
    base_font_px: int = 82,
    scale_mul: float = 1.0,
    font_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute exact font size, wrapped lines, stroke width, and pixel bounding box for one cue."""
    scale = min(width, height) / 1080.0
    max_w = (0.84 if width <= height else 0.80) * width
    size = max(18, int(round(base_font_px * scale * scale_mul)))
    min_size = max(14, int(round(62 * scale * scale_mul)))
    font = _load_font(size, font_path=font_path)
    lines = _wrap_tokens(cue['tokens'], font, max_w)

    # Shrink gently if any wrapped line still exceeds max_w
    while size > min_size and any(font.getlength(' '.join(t['word'] for t in ln)) > max_w for ln in lines):
        size -= max(1, int(round(3 * scale)))
        font = _load_font(size, font_path=font_path)
        lines = _wrap_tokens(cue['tokens'], font, max_w)

    stroke_w = max(2, int(round(7.5 * scale * scale_mul)))
    line_h = int(round(size * 1.18))
    total_h = line_h * len(lines)
    cx = width * 0.5
    cy = (0.835 * height) if width > height else (0.745 * height)
    top_y = cy - total_h * 0.5

    max_line_w = 0.0
    for ln in lines:
        txt = ' '.join(t['word'] for t in ln)
        max_line_w = max(max_line_w, float(font.getlength(txt)))

    pad_x = stroke_w + int(round(10 * scale))
    pad_y = stroke_w + int(round(8 * scale))
    bbox = [
        int(round(cx - max_line_w * 0.5 - pad_x)),
        int(round(top_y - pad_y)),
        int(round(cx + max_line_w * 0.5 + pad_x)),
        int(round(top_y + total_h + pad_y)),
    ]
    sz = safe_zone_rect(width, height)
    in_safe_zone = (bbox[0] >= sz[0] and bbox[1] >= sz[1] and bbox[2] <= sz[2] and bbox[3] <= sz[3])
    return {
        'font_size': size,
        'stroke_width': stroke_w,
        'line_height': line_h,
        'lines': lines,
        'center_x': cx,
        'top_y': top_y,
        'bbox': bbox,
        'safe_zone': list(sz),
        'in_safe_zone': in_safe_zone,
    }


def draw_dynamic_caption(
    im: Image.Image,
    cue: Dict[str, Any],
    t: float,
    base_font_px: int = 82,
    font_path: Optional[str] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Composite one `rbx_dynamic_story` caption cue onto an RGBA PIL image."""
    W, H = im.size
    age = max(0.0, float(t) - float(cue['start_s']))
    # Gentle 6% micro-pop over first 0.10s (3 frames), then rock-steady 1.00
    pop = 1.0 + 0.06 * max(0.0, 1.0 - age / 0.10)
    layout = resolve_caption_layout(cue, W, H, base_font_px=base_font_px, scale_mul=pop, font_path=font_path)
    font = _load_font(layout['font_size'], font_path=font_path)
    sw = layout['stroke_width']
    scale = min(W, H) / 1080.0
    sh_off = max(2, int(round(4.5 * scale)))

    # Soft dark backdrop shadow layer (subtle readability on bright/dark areas without heavy box)
    dr = ImageDraw.Draw(im)
    color_map = {
        'normal': (255, 255, 255, 255),
        'accent': (255, 224, 66, 255),  # restrained warm yellow
        'alert': (255, 82, 82, 255),    # crisp alert red
    }
    outline_col = (14, 16, 24, 255)
    shadow_col = (0, 0, 0, 210)
    space_w = float(font.getlength(' '))

    for li, ln in enumerate(layout['lines']):
        words_w = [float(font.getlength(tok['word'])) for tok in ln]
        line_w = sum(words_w) + space_w * max(0, len(ln) - 1)
        x = layout['center_x'] - line_w * 0.5
        y = layout['top_y'] + li * layout['line_height'] + layout['line_height'] * 0.5
        for tok, ww in zip(ln, words_w):
            tx = x + ww * 0.5
            fill = color_map.get(tok.get('highlight', 'normal'), color_map['normal'])
            # Subtle drop shadow
            dr.text((tx, y + sh_off), tok['word'], font=font, anchor='mm',
                    fill=shadow_col, stroke_width=sw + 1, stroke_fill=shadow_col)
            # Crisp main text + outline
            dr.text((tx, y), tok['word'], font=font, anchor='mm',
                    fill=fill, stroke_width=sw, stroke_fill=outline_col)
            x += ww + space_w
    return im, layout


def _boxes_overlap(a: List[int], b: List[int]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def validate_and_export_caption_qa(
    project_dir: str,
    cues: List[Dict[str, Any]],
    width: int,
    height: int,
    spec: Optional[Dict[str, Any]] = None,
    word_items: Optional[List[Dict[str, Any]]] = None,
    timing_provenance: str = 'native_kokoro',
    out_cues_json: Optional[Path] = None,
    out_qa_csv: Optional[Path] = None,
    base_font_px: int = 82,
    font_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Audit captions for coverage, timing sync, safe-zone compliance, and timer/head overlap."""
    d = Path(project_dir)
    spec = spec or {}
    dur = float(spec.get('dur', 0.0))
    fps = int(spec.get('fps', 30))

    # Load scene_metrics.json if available to check actual head & visible timer screen positions
    sm_p = d / 'scene_metrics.json'
    metrics = json.loads(sm_p.read_text(encoding='utf8')) if sm_p.is_file() else {'samples': []}
    samples = metrics.get('samples') or []

    errors: List[str] = []
    warnings: List[str] = []
    qa_rows: List[Dict[str, Any]] = []

    # Check word coverage & stale timing
    total_input_words = len(word_items) if word_items is not None else sum(c['word_count'] for c in cues)
    covered_words = sum(c['word_count'] for c in cues)
    if total_input_words == 0:
        errors.append('No words available for captions (missing or empty words.json / voice_timing.json)')
    elif covered_words != total_input_words:
        errors.append(f'Caption word coverage mismatch: {covered_words} != {total_input_words}')

    if cues and dur > 0 and float(cues[-1]['start_s']) > dur + 0.05:
        errors.append(f'Stale timing: last caption starts at {cues[-1]["start_s"]}s > spec.dur {dur}s')

    prev_end = -1e-6
    for c in cues:
        s0, s1 = float(c['start_s']), float(c['end_s'])
        if s1 <= s0:
            errors.append(f'{c["cue_id"]}: non-positive duration ({s0}..{s1})')
        if s0 < prev_end - 1e-4:
            errors.append(f'{c["cue_id"]}: overlaps previous cue ({s0} < {prev_end})')
        prev_end = s1

        # Verify no leaked metadata speaker tag
        if re.search(r'\[(NARRATOR|CLASSMATE|NOAH|[A-Z_]{3,})\]', c['text']):
            errors.append(f'{c["cue_id"]}: leaked speaker metadata tag in {c["text"]!r}')

        lay = resolve_caption_layout(c, width, height, base_font_px=base_font_px, scale_mul=1.0, font_path=font_path)
        bb = lay['bbox']
        if not lay['in_safe_zone']:
            warnings.append(f'{c["cue_id"]}: bbox {bb} outside safe_zone {lay["safe_zone"]}')

        # Check overlap against visible timers and subject heads sampled during [s0, s1]
        timer_overlap = False
        head_overlap = False
        for smp in samples:
            tf = float(smp.get('t', smp.get('frame', 0) / float(fps)))
            if not (s0 - 0.05 <= tf <= s1 + 0.05):
                continue
            for rinfo in (smp.get('rules') or {}).values():
                if not rinfo.get('visible') or not rinfo.get('screen'):
                    continue
                sx, sy = float(rinfo['screen'][0]), float(rinfo['screen'][1])
                if 0.0 <= sx <= 1.0 and 0.0 <= sy <= 1.0:
                    tx, ty = int(sx * width), int((1.0 - sy) * height)
                    tbox = [tx - int(0.11 * width), ty - int(0.04 * height), tx + int(0.11 * width), ty + int(0.04 * height)]
                    if _boxes_overlap(bb, tbox):
                        timer_overlap = True
            for ainfo in (smp.get('actors') or {}).values():
                if not ainfo.get('in_frame') or not ainfo.get('head_screen'):
                    continue
                sx, sy = float(ainfo['head_screen'][0]), float(ainfo['head_screen'][1])
                if 0.0 <= sx <= 1.0 and 0.0 <= sy <= 1.0:
                    hx, hy = int(sx * width), int((1.0 - sy) * height)
                    hbox = [hx - int(0.09 * width), hy - int(0.05 * height), hx + int(0.09 * width), hy + int(0.05 * height)]
                    if _boxes_overlap(bb, hbox):
                        head_overlap = True

        if timer_overlap:
            errors.append(f'{c["cue_id"]}: overlaps visible overhead timer at {s0:.2f}s..{s1:.2f}s')

        qa_rows.append({
            'cue_id': c['cue_id'],
            'text': c['text'],
            'start_s': c['start_s'],
            'end_s': c['end_s'],
            'word_count': c['word_count'],
            'line_count': len(lay['lines']),
            'font_size_px': lay['font_size'],
            'bbox_x0': bb[0],
            'bbox_y0': bb[1],
            'bbox_x1': bb[2],
            'bbox_y1': bb[3],
            'in_safe_zone': lay['in_safe_zone'],
            'timer_overlap': timer_overlap,
            'head_overlap': head_overlap,
            'timing_provenance': c.get('timing_provenance', timing_provenance),
        })

    cues_doc = {
        'schema_version': '1.0',
        'style': 'rbx_dynamic_story',
        'resolution': [int(width), int(height)],
        'timing_provenance': timing_provenance,
        'word_coverage': {'covered': covered_words, 'total': total_input_words},
        'ok': len(errors) == 0,
        'errors': errors,
        'warnings': warnings,
        'cues': cues,
    }
    p_json = out_cues_json or (d / 'CAPTION_CUES.json')
    p_json.parent.mkdir(parents=True, exist_ok=True)
    p_json.write_text(json.dumps(cues_doc, indent=2), encoding='utf8')

    p_csv = out_qa_csv or (d / 'CAPTION_QA.csv')
    p_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'cue_id', 'text', 'start_s', 'end_s', 'word_count', 'line_count', 'font_size_px',
        'bbox_x0', 'bbox_y0', 'bbox_x1', 'bbox_y1', 'in_safe_zone', 'timer_overlap',
        'head_overlap', 'timing_provenance',
    ]
    with p_csv.open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(qa_rows)
    return cues_doc
