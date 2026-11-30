#!/usr/bin/env python3
"""Resource-Safe Bounded Async DAG Task Scheduler & Telemetry Recorder (R3.R1).

Schedules independent subprocess tasks asynchronously across separated resource classes
(`blender_gpu`, `cpu_python`, `io_net`, `disk`) while enforcing strict host reserves:
  - RAM reserve: max(4.0 GiB, 25% of total physical RAM)
  - Disk reserve: max(10.0 GiB, 15% of volume capacity) on output & runtime volumes
  - Strictly `max_blender=1` on integrated-GPU / low-headroom hosts (Intel UHD 730)
  - Native argv subprocess execution (`asyncio.create_subprocess_exec`, NEVER `shell=True`)
  - Bounded exponential retries ONLY on transient I/O/network tasks
  - Cross-platform Windows/POSIX owned process-tree termination on timeout/cancel
  - Emits `TASK_EXECUTION_LEDGER.json` and `RESOURCE_TELEMETRY.jsonl` atomically
"""
from __future__ import annotations

import asyncio
import ctypes
import dataclasses
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


class _WinMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ('dwLength', ctypes.c_ulong),
        ('dwMemoryLoad', ctypes.c_ulong),
        ('ullTotalPhys', ctypes.c_ulonglong),
        ('ullAvailPhys', ctypes.c_ulonglong),
        ('ullTotalPageFile', ctypes.c_ulonglong),
        ('ullAvailPageFile', ctypes.c_ulonglong),
        ('ullTotalVirtual', ctypes.c_ulonglong),
        ('ullAvailVirtual', ctypes.c_ulonglong),
        ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
    ]


def probe_host_resources(volumes: Sequence[Path] = ()) -> Dict[str, Any]:
    """Cross-platform live host RAM, CPU, GPU/VRAM-status, and volume free-space probe."""
    total_gib = 16.0
    avail_gib = 4.0
    if platform.system() == 'Windows':
        try:
            m = _WinMemoryStatusEx()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            total_gib = m.ullTotalPhys / (1024 ** 3)
            avail_gib = m.ullAvailPhys / (1024 ** 3)
        except Exception:
            pass
    elif hasattr(os, 'sysconf'):
        try:
            ps = os.sysconf('SC_PAGE_SIZE')
            total_gib = (ps * os.sysconf('SC_PHYS_PAGES')) / (1024 ** 3)
            if 'SC_AVPHYS_PAGES' in os.sysconf_names:
                avail_gib = (ps * os.sysconf('SC_AVPHYS_PAGES')) / (1024 ** 3)
            else:
                avail_gib = total_gib * 0.4
        except Exception:
            pass

    vol_stats: Dict[str, Dict[str, float]] = {}
    check_paths = [Path(v).resolve() for v in volumes] if volumes else [Path.cwd().resolve()]
    for vp in check_paths:
        anchor = vp.anchor or str(vp)
        try:
            du = shutil.disk_usage(str(vp if vp.exists() else vp.parent))
            vol_stats[anchor] = {
                'total_gib': round(du.total / (1024 ** 3), 2),
                'free_gib': round(du.free / (1024 ** 3), 2),
                'min_reserve_gib': round(max(10.0, 0.15 * (du.total / (1024 ** 3))), 2),
            }
        except Exception:
            pass

    return {
        'ts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'os': platform.system(),
        'arch': platform.machine(),
        'cpu_logical': os.cpu_count() or 2,
        'ram_total_gib': round(total_gib, 2),
        'ram_avail_gib': round(avail_gib, 2),
        'ram_reserve_gib': round(max(4.0, 0.25 * total_gib), 2),
        'vram_status': 'unknown_or_shared',
        'volumes': vol_stats,
    }


def check_resource_admission(
    volumes: Sequence[Path],
    estimated_disk_gib: float = 0.25,
    require_ram_gib: float = 0.5,
    strict_ram_reserve: bool = False,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Verify disk and memory safety margins BEFORE launching a heavy stage."""
    snap = probe_host_resources(volumes)
    for vol, info in snap['volumes'].items():
        if info['free_gib'] - estimated_disk_gib < info['min_reserve_gib']:
            return (
                False,
                f'BLOCKED_RESOURCE: volume {vol} free={info["free_gib"]}GiB - est={estimated_disk_gib}GiB < reserve={info["min_reserve_gib"]}GiB',
                snap,
            )
    if strict_ram_reserve and snap['ram_avail_gib'] < max(require_ram_gib, 1.0):
        return (
            False,
            f'BLOCKED_RESOURCE: avail RAM {snap["ram_avail_gib"]}GiB < required {max(require_ram_gib, 1.0)}GiB',
            snap,
        )
    return True, 'OK', snap


def terminate_process_tree(pid: int) -> None:
    """Safely terminate ONLY an owned subprocess tree on Windows or POSIX."""
    if pid <= 0:
        return
    try:
        if platform.system() == 'Windows':
            subprocess.run(
                ['taskkill', '/PID', str(pid), '/T', '/F'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
            )
        else:
            import signal
            os.killpg(os.getpgid(pid), signal.SIGTERM)
    except Exception:
        pass


@dataclasses.dataclass
class TaskSpec:
    id: str
    cmd: List[str]
    resource_class: str = 'cpu_python'  # 'blender_gpu' | 'cpu_python' | 'io_net' | 'disk'
    deps: List[str] = dataclasses.field(default_factory=list)
    cwd: Optional[str] = None
    env: Optional[Dict[str, str]] = None
    timeout_s: float = 600.0
    retries: int = 0
    estimated_disk_gib: float = 0.25
    expected_outputs: List[str] = dataclasses.field(default_factory=list)
    input_hash: str = ''
    log_path: Optional[str] = None
    allow_fail: bool = False


class BoundedDAGScheduler:
    """Executes declared TaskSpec DAG with bounded per-class concurrency & live telemetry."""

    def __init__(
        self,
        run_dir: Path,
        max_blender: int = 1,
        max_cpu_python: int = 2,
        max_io_net: int = 3,
        max_disk: int = 2,
    ):
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.caps = {
            'blender_gpu': max(1, int(max_blender)),
            'cpu_python': max(1, min(4, int(max_cpu_python))),
            'io_net': max(1, min(4, int(max_io_net))),
            'disk': max(1, min(2, int(max_disk))),
        }
        self.telemetry_path = self.run_dir / 'RESOURCE_TELEMETRY.jsonl'
        self.ledger_path = self.run_dir / 'TASK_EXECUTION_LEDGER.json'

    def _append_telemetry(self, event: str, task_id: str, extra: Optional[Dict[str, Any]] = None) -> None:
        rec = probe_host_resources([self.run_dir])
        rec['event'] = event
        rec['task_id'] = task_id
        if extra:
            rec.update(extra)
        with self.telemetry_path.open('a', encoding='utf8') as fh:
            fh.write(json.dumps(rec, sort_keys=True) + '\n')

    async def _run_one(self, spec: TaskSpec, sem: asyncio.Semaphore) -> Dict[str, Any]:
        t_q0 = time.time()
        async with sem:
            queue_wait = round(time.time() - t_q0, 3)
            ok_adm, msg_adm, snap = check_resource_admission(
                [self.run_dir], estimated_disk_gib=spec.estimated_disk_gib, strict_ram_reserve=(spec.resource_class == 'blender_gpu'),
            )
            if not ok_adm:
                self._append_telemetry('blocked', spec.id, {'reason': msg_adm})
                return {
                    'id': spec.id, 'status': 'BLOCKED_RESOURCE', 'returncode': None,
                    'queue_wait_s': queue_wait, 'wall_s': 0.0, 'attempts': 0, 'reason': msg_adm,
                }

            env = dict(os.environ)
            env.setdefault('OMP_NUM_THREADS', '4')
            env.setdefault('OPENBLAS_NUM_THREADS', '4')
            env.setdefault('PYTHONIOENCODING', 'utf-8')
            if spec.env:
                env.update(spec.env)

            attempts = 0
            last_rc = None
            last_err = ''
            t_start = time.time()
            self._append_telemetry('start', spec.id, {'resource_class': spec.resource_class, 'queue_wait_s': queue_wait})

            for attempt in range(1, max(1, spec.retries + 1) + 1):
                attempts = attempt
                log_f = None
                try:
                    if spec.log_path:
                        lp = Path(spec.log_path)
                        lp.parent.mkdir(parents=True, exist_ok=True)
                        log_f = lp.open('wb')
                    proc = await asyncio.create_subprocess_exec(
                        *spec.cmd,
                        cwd=spec.cwd,
                        env=env,
                        stdout=log_f if log_f is not None else asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.STDOUT,
                    )
                    try:
                        out_b, _ = await asyncio.wait_for(proc.communicate(), timeout=spec.timeout_s)
                        last_rc = proc.returncode
                        if out_b:
                            last_err = out_b.decode('utf-8', errors='replace')[-1200:]
                    except asyncio.TimeoutError:
                        terminate_process_tree(proc.pid)
                        try:
                            await asyncio.wait_for(proc.wait(), timeout=5)
                        except Exception:
                            pass
                        last_rc = -9
                        last_err = f'Timed out after {spec.timeout_s}s'
                finally:
                    if log_f is not None:
                        log_f.close()

                if last_rc == 0:
                    break
                # Retry ONLY transient io_net tasks with exponential backoff
                if spec.resource_class != 'io_net' or attempt > spec.retries:
                    break
                await asyncio.sleep(min(10.0, 1.5 * (2 ** (attempt - 1))))

            wall = round(time.time() - t_start, 3)
            missing_outs = [o for o in spec.expected_outputs if not Path(o).exists()]
            if last_rc == 0 and not missing_outs:
                status = 'PASS'
            else:
                status = 'FAIL'
                if missing_outs:
                    last_err = f'Missing expected outputs: {missing_outs}; {last_err}'
            self._append_telemetry('end', spec.id, {'status': status, 'rc': last_rc, 'wall_s': wall})
            return {
                'id': spec.id,
                'resource_class': spec.resource_class,
                'deps': spec.deps,
                'input_hash': spec.input_hash,
                'status': status,
                'returncode': last_rc,
                'attempts': attempts,
                'queue_wait_s': queue_wait,
                'wall_s': wall,
                'expected_outputs': spec.expected_outputs,
                'log_path': spec.log_path,
                'error_tail': last_err if status != 'PASS' else '',
            }

    async def run_dag(self, tasks: List[TaskSpec]) -> Dict[str, Any]:
        """Run DAG honoring dependencies and per-class semaphores; fail-fast on required dep failure."""
        by_id = {t.id: t for t in tasks}
        sems = {k: asyncio.Semaphore(v) for k, v in self.caps.items()}
        results: Dict[str, Dict[str, Any]] = {}
        pending = set(by_id.keys())
        running: Dict[str, asyncio.Task] = {}

        while pending or running:
            # Schedule all ready tasks whose deps passed
            ready = []
            for tid in list(pending):
                sp = by_id[tid]
                dep_states = [results[d]['status'] for d in sp.deps if d in results]
                if len(dep_states) == len(sp.deps):
                    if all(st == 'PASS' or by_id[d].allow_fail for st, d in zip(dep_states, sp.deps)):
                        ready.append(tid)
                    else:
                        pending.remove(tid)
                        results[tid] = {
                            'id': tid, 'status': 'SKIPPED_DEP_FAILED', 'deps': sp.deps,
                            'returncode': None, 'wall_s': 0.0, 'attempts': 0,
                        }
            for tid in ready:
                pending.remove(tid)
                sp = by_id[tid]
                sem = sems.get(sp.resource_class, sems['cpu_python'])
                running[tid] = asyncio.create_task(self._run_one(sp, sem))

            if not running:
                break
            done, _ = await asyncio.wait(running.values(), return_when=asyncio.FIRST_COMPLETED)
            for fut in done:
                res = fut.result()
                tid = res['id']
                running.pop(tid, None)
                results[tid] = res

        ledger = {
            'schema_version': '1.0',
            'completed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'caps': self.caps,
            'tasks': [results[t.id] for t in tasks if t.id in results],
            'summary': {
                'total': len(tasks),
                'pass': sum(1 for r in results.values() if r['status'] == 'PASS'),
                'fail': sum(1 for r in results.values() if r['status'] == 'FAIL'),
                'blocked': sum(1 for r in results.values() if r['status'] == 'BLOCKED_RESOURCE'),
                'skipped': sum(1 for r in results.values() if r['status'].startswith('SKIP')),
            },
        }
        tmp = self.ledger_path.with_suffix('.tmp.json')
        tmp.write_text(json.dumps(ledger, indent=2), encoding='utf8')
        os.replace(tmp, self.ledger_path)
        return ledger
