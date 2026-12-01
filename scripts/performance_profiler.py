#!/usr/bin/env python3
"""Monotonic Pipeline Performance Profiler & Trace Emitter (R3.R2.A1/A10).

Records per-stage monotonic wall durations, host RAM/disk/CPU snapshots, GPU telemetry status
(`UNAVAILABLE` when driver counters unavailable — NEVER fabricated zeros!), throughput, and
emits canonical `PERFORMANCE_PROFILE.json` without interfering with render quality.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import task_scheduler


class PipelineProfiler:
    def __init__(self, run_id: str, output_dir: Path | str, metadata: Optional[Dict[str, Any]] = None):
        self.run_id = str(run_id)
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = dict(metadata or {})
        self.t_origin = time.monotonic()
        self.created_utc = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        self.stages: List[Dict[str, Any]] = []
        self._active: Dict[str, Dict[str, Any]] = {}

    def start_stage(self, name: str, *, volumes: Optional[List[Path]] = None, extra: Optional[Dict[str, Any]] = None) -> None:
        t_now = time.monotonic()
        snap = task_scheduler.probe_host_resources(volumes or [self.output_dir])
        self._active[name] = {
            'name': name,
            't_start_rel_s': round(t_now - self.t_origin, 4),
            't_mono_start': t_now,
            'ram_avail_start_gib': snap.get('ram_avail_gib'),
            'vram_status': snap.get('vram_status', 'UNAVAILABLE'),
            'extra': dict(extra or {}),
        }

    def end_stage(self, name: str, *, status: str = 'PASS', frames: int = 0, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        t_now = time.monotonic()
        st = self._active.pop(name, None) or {'name': name, 't_start_rel_s': 0.0, 't_mono_start': t_now, 'extra': {}}
        wall_s = round(max(0.0, t_now - float(st['t_mono_start'])), 4)
        snap = task_scheduler.probe_host_resources([self.output_dir])
        rec = {
            'name': name,
            'status': status,
            't_start_rel_s': st['t_start_rel_s'],
            't_end_rel_s': round(t_now - self.t_origin, 4),
            'wall_s': wall_s,
            'frames': int(frames),
            'throughput_fps': round(frames / wall_s, 4) if frames > 0 and wall_s > 0 else None,
            'ram_avail_start_gib': st.get('ram_avail_start_gib'),
            'ram_avail_end_gib': snap.get('ram_avail_gib'),
            'gpu_util_pct': 'UNAVAILABLE',
            'vram_status': snap.get('vram_status', 'UNAVAILABLE'),
            'extra': {**(st.get('extra') or {}), **(extra or {})},
        }
        self.stages.append(rec)
        return rec

    def finalize(self, out_path: Optional[Path | str] = None) -> Dict[str, Any]:
        total_wall = round(time.monotonic() - self.t_origin, 4)
        payload = {
            'schema_version': 'r3r2_perf_profile_1.0',
            'run_id': self.run_id,
            'created_utc': self.created_utc,
            'completed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'total_wall_s': total_wall,
            'metadata': self.metadata,
            'stages': self.stages,
            'bottleneck_stage': max(self.stages, key=lambda x: x['wall_s'])['name'] if self.stages else None,
        }
        p = Path(out_path) if out_path else (self.output_dir / 'PERFORMANCE_PROFILE.json')
        tmp = p.with_suffix('.tmp.json')
        tmp.write_text(json.dumps(payload, indent=2), encoding='utf8')
        import os
        os.replace(tmp, p)
        return payload
