#!/usr/bin/env python3
"""Reproducible Matched Baseline-vs-Candidate Benchmark & Visual Parity Harness (R3.R2.A10).

Compares an immutable HF1 baseline worktree against the R3.R2 candidate engine under identical
hardware, resolution, FPS, samples, lighting, voice, and audio settings — alternating order to
reduce thermal bias, measuring real wall throughput, compile breakdown, visual SSIM/MAE parity,
and emitting side-by-side contact sheets + CSV/JSON evidence.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw


def compare_frame_pair(path_a: Path, path_b: Path) -> Dict[str, Any]:
    """Compute exact pixel SHA equality, normalized MAE [0..1], and global luminance SSIM."""
    with Image.open(path_a) as ia, Image.open(path_b) as ib:
        a = np.asarray(ia.convert('RGB'), dtype=np.float32)
        b = np.asarray(ib.convert('RGB'), dtype=np.float32)
    if a.shape != b.shape:
        return {'shape_match': False, 'mae_norm': 1.0, 'ssim': 0.0, 'exact_px': False}
    mae_255 = float(np.abs(a - b).mean())
    mae_norm = mae_255 / 255.0
    ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ma, mb = float(ya.mean()), float(yb.mean())
    va, vb = float(ya.var()), float(yb.var())
    cov = float(((ya - ma) * (yb - mb)).mean())
    ssim = float(((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2)))
    return {
        'shape_match': True,
        'mae_255': round(mae_255, 6),
        'mae_norm': round(mae_norm, 6),
        'ssim': round(ssim, 6),
        'exact_px': bool(mae_255 == 0.0),
    }


def build_parity_contact_sheet(
    dir_a: Path,
    dir_b: Path,
    frames: Sequence[int],
    out_path: Path,
    label_a: str = 'HF1_BASE',
    label_b: str = 'R3R2_CAND',
) -> Path:
    """Render side-by-side (Baseline | Candidate | 10x AbsDiff) visual parity contact sheet."""
    sel = list(frames)[:8]
    tw, th = 270, 480
    cols = 3
    rows = max(1, len(sel))
    sheet = Image.new('RGB', (tw * cols, th * rows), (12, 14, 20))
    draw = ImageDraw.Draw(sheet)
    for r_i, f in enumerate(sel):
        pa, pb = dir_a / f'{f:05d}.jpg', dir_b / f'{f:05d}.jpg'
        if not (pa.is_file() and pb.is_file()):
            continue
        ia = Image.open(pa).convert('RGB').resize((tw, th), Image.Resampling.LANCZOS)
        ib = Image.open(pb).convert('RGB').resize((tw, th), Image.Resampling.LANCZOS)
        diff = np.clip(np.abs(np.asarray(ia, dtype=np.int16) - np.asarray(ib, dtype=np.int16)) * 10, 0, 255).astype(np.uint8)
        idiff = Image.fromarray(diff, mode='RGB')
        y = r_i * th
        sheet.paste(ia, (0, y))
        sheet.paste(ib, (tw, y))
        sheet.paste(idiff, (tw * 2, y))
        m = compare_frame_pair(pa, pb)
        for ci, txt in enumerate((f'{label_a} f{f:05d}', f'{label_b} f{f:05d}', f'10xDIFF ssim={m["ssim"]:.5f} mae={m["mae_norm"]:.5f}')):
            x = ci * tw
            draw.rectangle([x, y, x + tw, y + 26], fill=(0, 0, 0))
            draw.text((x + 6, y + 6), txt, fill=(255, 238, 120))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)
    return out_path


def write_csv_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open('w', newline='', encoding='utf8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
