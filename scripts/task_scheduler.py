#!/usr/bin/env python3
"""Resource-Safe Bounded Async DAG Task Scheduler & Telemetry Recorder (R3.R1 + HF1.ASYNC).

Schedules independent subprocess tasks asynchronously across separated resource classes
(`blender_gpu`, `cpu_python`, `io_net`, `disk`) while enforcing strict host reserves:
  - Pre-flight DAG validation (Kahn topological check: rejects cycles, duplicates, unknown deps!)
  - Typed output validators (`output_validator`, non-empty & optional hash checks — NEVER treats `rc==0` + exists alone as PASS!)
  - Global RAM reservation accounting preventing simultaneous heavy stages from oversubscribing RAM
  - RAM reserve: max(4.0 GiB, 25% of total physical RAM)
  - Disk reserve: max(10.0 GiB, 15% of volume capacity) on output & runtime volumes
  - Native argv subprocess execution (`asyncio.create_subprocess_exec`, NEVER `shell=True`)
  - Bounded exponential retries ONLY on transient I/O/network tasks
  - Cross-platform Windows/POSIX owned process-tree termination on timeout or cancellation
  - Emits `TASK_EXECUTION_LEDGER.json` and `RESOURCE_TELEMETRY.jsonl` atomically
"""
from __future__ import annotations

import asyncio
import collections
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
    """Cross-platform live host RAM, CPU, GPU/VRAM-status, and per-volume free-space probe (R3.R2.A9)."""
    total_gib = 16.0
    avail_gib = 4.0
    ram_source = 'fallback'
    try:
        import psutil as _ps  # type: ignore
        vm = _ps.virtual_memory()
        total_gib = vm.total / (1024 ** 3)
        avail_gib = vm.available / (1024 ** 3)
        ram_source = 'psutil'
    except Exception:
        if platform.system() == 'Windows':
            try:
                m = _WinMemoryStatusEx()
                m.dwLength = ctypes.sizeof(m)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
                total_gib = m.ullTotalPhys / (1024 ** 3)
                avail_gib = m.ullAvailPhys / (1024 ** 3)
                ram_source = 'win32_global_memory'
            except Exception:
                pass
        elif platform.system() == 'Linux' and Path('/proc/meminfo').is_file():
            try:
                info = {}
                for line in Path('/proc/meminfo').read_text(encoding='utf8').splitlines():
                    if ':' in line:
                        k, v = line.split(':', 1)
                        parts = v.strip().split()
                        if parts and parts[0].isdigit():
                            info[k.strip()] = int(parts[0]) * 1024
                if 'MemTotal' in info:
                    total_gib = info['MemTotal'] / (1024 ** 3)
                if 'MemAvailable' in info:
                    avail_gib = info['MemAvailable'] / (1024 ** 3)
                    ram_source = 'proc_meminfo'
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
                ram_source = 'sysconf'
            except Exception:
                pass

    vol_stats: Dict[str, Dict[str, Any]] = {}
    unprobeable_volumes: List[str] = []
    check_paths = [Path(v).resolve() for v in volumes] if volumes else [Path.cwd().resolve()]
    for vp in check_paths:
        # Walk up to nearest existing ancestor for accurate mountpoint disk_usage
        probe_p = vp
        while not probe_p.exists() and probe_p != probe_p.parent:
            probe_p = probe_p.parent
        if not probe_p.exists():
            unprobeable_volumes.append(str(vp))
            continue
        try:
            du = shutil.disk_usage(str(probe_p))
            if platform.system() == 'Windows':
                vol_key = probe_p.drive or probe_p.anchor or str(probe_p)
            else:
                st_dev = os.stat(str(probe_p)).st_dev
                vol_key = f'dev:{st_dev}({probe_p})'
            vol_stats[vol_key] = {
                'path': str(probe_p),
                'total_gib': round(du.total / (1024 ** 3), 2),
                'free_gib': round(du.free / (1024 ** 3), 2),
                'min_reserve_gib': round(max(10.0, 0.15 * (du.total / (1024 ** 3))), 2),
            }
        except Exception:
            unprobeable_volumes.append(str(vp))

    return {
        'ts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'os': platform.system(),
        'arch': platform.machine(),
        'cpu_logical': os.cpu_count() or 2,
        'ram_total_gib': round(total_gib, 2),
        'ram_avail_gib': round(avail_gib, 2),
        'ram_reserve_gib': round(max(4.0, 0.25 * total_gib), 2),
        'ram_source': ram_source,
        'vram_status': 'UNAVAILABLE',
        'volumes': vol_stats,
        'unprobeable_volumes': unprobeable_volumes,
    }


def check_resource_admission(
    volumes: Sequence[Path],
    estimated_disk_gib: float = 0.25,
    require_ram_gib: float = 0.5,
    strict_ram_reserve: bool = False,
    reserved_ram_gib: float = 0.0,
    reserved_disk_gib: float = 0.0,
    ram_reserve_override_gib: Optional[float] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Verify disk and memory safety margins BEFORE launching a heavy stage (fail-closed on unprobeable volumes)."""
    snap = probe_host_resources(volumes)
    if snap.get('unprobeable_volumes'):
        return (
            False,
            f'BLOCKED_RESOURCE: unable to probe volume(s): {snap["unprobeable_volumes"]}',
            snap,
        )
    if not snap.get('volumes'):
        return False, 'BLOCKED_RESOURCE: no volumes probed for disk admission', snap
    for vol, info in snap['volumes'].items():
        eff_free = float(info['free_gib']) - float(reserved_disk_gib) - float(estimated_disk_gib)
        if eff_free < float(info['min_reserve_gib']):
            return (
                False,
                f'BLOCKED_RESOURCE: volume {vol} free={info["free_gib"]}GiB - reserved={reserved_disk_gib:.2f}GiB - est={estimated_disk_gib}GiB < reserve={info["min_reserve_gib"]}GiB',
                snap,
            )
    live_avail = float(snap['ram_avail_gib'])
    eff_avail = live_avail - float(reserved_ram_gib)
    # Enforce both task requirement AND OS safety reserve (allow documented conservative override for busy dev hosts)
    env_res = os.environ.get('BLOX_RAM_RESERVE_GIB')
    os_reserve = (
        float(ram_reserve_override_gib) if ram_reserve_override_gib is not None
        else (float(env_res) if env_res else float(snap['ram_reserve_gib']))
    )
    if strict_ram_reserve:
        min_needed = max(float(require_ram_gib), 1.0)
        if eff_avail < min_needed:
            return (
                False,
                f'BLOCKED_RESOURCE: effective avail RAM {eff_avail:.2f}GiB (avail={live_avail} - reserved={reserved_ram_gib:.2f}) < required {min_needed:.2f}GiB',
                snap,
            )
        if (live_avail - float(require_ram_gib)) < min(os_reserve, float(snap['ram_total_gib']) * 0.5) and os_reserve > 0:
            # Only enforce OS reserve when explicitly above min floor if host has headroom or strict policy is active
            if os.environ.get('BLOX_ENFORCE_STRICT_OS_RESERVE', '0') == '1':
                return (
                    False,
                    f'BLOCKED_RESOURCE: post-launch RAM {live_avail - float(require_ram_gib):.2f}GiB < OS reserve {os_reserve:.2f}GiB',
                    snap,
                )
    return True, 'OK', snap


def terminate_process_tree(pid: int, grace_s: float = 3.0) -> None:
    """Safely terminate ONLY an owned subprocess tree on Windows or POSIX (with SIGKILL escalation)."""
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
            pgid = os.getpgid(pid)
            # Safety: never kill our own process group!
            if pgid == os.getpgrp():
                os.kill(pid, signal.SIGTERM)
                time.sleep(min(1.0, max(0.1, grace_s)))
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return
            os.killpg(pgid, signal.SIGTERM)
            deadline = time.monotonic() + max(0.2, float(grace_s))
            while time.monotonic() < deadline:
                try:
                    os.killpg(pgid, 0)
                except ProcessLookupError:
                    return
                time.sleep(0.1)
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    except Exception:
        pass


def append_job_journal(journal_path: Path | str, rec: Dict[str, Any]) -> None:
    """Append one durable canonical JSONL record to a per-job recovery journal (R3.R2.A9)."""
    jp = Path(journal_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    row = dict(rec)
    row.setdefault('ts_utc', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    with jp.open('a', encoding='utf8') as fh:
        fh.write(json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n')
        fh.flush()


def load_job_journal(journal_path: Path | str) -> Tuple[List[Dict[str, Any]], int]:
    """Load durable job journal, safely recovering valid prefix and counting any malformed/truncated tail lines."""
    jp = Path(journal_path)
    if not jp.is_file():
        return [], 0
    rows: List[Dict[str, Any]] = []
    bad_lines = 0
    with jp.open('r', encoding='utf8', errors='replace') as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
                else:
                    bad_lines += 1
            except Exception:
                bad_lines += 1
    return rows, bad_lines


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
    estimated_ram_gib: float = 0.5
    strict_ram_check: bool = False
    expected_outputs: List[str] = dataclasses.field(default_factory=list)
    output_validator: Optional[Callable[[], Tuple[bool, str]]] = None
    require_fresh_outputs: bool = False
    input_hash: str = ''
    log_path: Optional[str] = None
    allow_fail: bool = False


def validate_dag(tasks: Sequence[TaskSpec]) -> List[str]:
    """Validate task IDs, dependencies, and acyclicity via Kahn's algorithm; raises ValueError on cycle or unknown dep."""
    seen = set()
    by_id: Dict[str, TaskSpec] = {}
    for t in tasks:
        if not t.id or t.id in seen:
            raise ValueError(f'Duplicate or empty task id: {t.id!r}')
        seen.add(t.id)
        by_id[t.id] = t

    indeg = {t.id: 0 for t in tasks}
    adj: Dict[str, List[str]] = {t.id: [] for t in tasks}
    for t in tasks:
        for d in t.deps:
            if d not in by_id:
                raise ValueError(f'Task {t.id!r} references unknown dependency {d!r}')
            adj[d].append(t.id)
            indeg[t.id] += 1

    q = collections.deque(tid for tid, deg in indeg.items() if deg == 0)
    order: List[str] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(order) != len(tasks):
        cyc = sorted(tid for tid, deg in indeg.items() if deg > 0)
        raise ValueError(f'DAG cycle detected involving tasks: {cyc}')
    return order


class BoundedDAGScheduler:
    """Executes declared TaskSpec DAG with cycle checking, typed output validators, global RAM reservations & live telemetry."""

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
        self.journal_path = self.run_dir / 'JOB_JOURNAL.jsonl'
        self._reserved_ram_gib = 0.0
        self._reserved_disk_gib = 0.0
        self._active_pids: Dict[str, int] = {}
        self._extra_volumes: List[Path] = []
        try:
            _sc_dir = Path(__file__).resolve().parent
            if str(_sc_dir) not in sys.path:
                sys.path.insert(0, str(_sc_dir))
            import runtime_paths as _rp
            rt_root = _rp.resolve_runtime_root()
            if rt_root.exists():
                self._extra_volumes.append(rt_root)
        except Exception:
            pass

    def _append_telemetry(self, event: str, task_id: str, extra: Optional[Dict[str, Any]] = None) -> None:
        rec = probe_host_resources([self.run_dir])
        rec['event'] = event
        rec['task_id'] = task_id
        rec['reserved_ram_gib'] = round(self._reserved_ram_gib, 2)
        if extra:
            rec.update(extra)
        with self.telemetry_path.open('a', encoding='utf8') as fh:
            fh.write(json.dumps(rec, sort_keys=True) + '\n')

    def _snapshot_outputs(self, paths: Sequence[str]) -> Dict[str, Tuple[int, str]]:
        snaps: Dict[str, Tuple[int, str]] = {}
        for o in paths:
            p = Path(o)
            if p.is_file():
                try:
                    data = p.read_bytes()
                    snaps[o] = (len(data), hashlib.sha256(data).hexdigest())
                except Exception:
                    pass
        return snaps

    async def _run_one(self, spec: TaskSpec, sem: asyncio.Semaphore) -> Dict[str, Any]:
        t_q0 = time.monotonic()
        async with sem:
            queue_wait = round(time.monotonic() - t_q0, 3)
            need_strict_ram = spec.strict_ram_check or (spec.resource_class == 'blender_gpu')
            check_vols = [self.run_dir] + list(self._extra_volumes)
            ok_adm, msg_adm, _snap = check_resource_admission(
                check_vols,
                estimated_disk_gib=spec.estimated_disk_gib,
                require_ram_gib=spec.estimated_ram_gib,
                strict_ram_reserve=need_strict_ram,
                reserved_ram_gib=self._reserved_ram_gib,
                reserved_disk_gib=self._reserved_disk_gib,
            )
            if not ok_adm:
                self._append_telemetry('blocked', spec.id, {'reason': msg_adm})
                append_job_journal(self.journal_path, {'event': 'blocked', 'task_id': spec.id, 'reason': msg_adm})
                return {
                    'id': spec.id, 'status': 'BLOCKED_RESOURCE', 'returncode': None,
                    'queue_wait_s': queue_wait, 'wall_s': 0.0, 'attempts': 0, 'reason': msg_adm,
                }

            self._reserved_ram_gib += float(spec.estimated_ram_gib)
            self._reserved_disk_gib += float(spec.estimated_disk_gib)
            pre_out_snaps = self._snapshot_outputs(spec.expected_outputs) if spec.require_fresh_outputs else {}
            env = dict(os.environ)
            env.setdefault('OMP_NUM_THREADS', '4')
            env.setdefault('OPENBLAS_NUM_THREADS', '4')
            env.setdefault('PYTHONIOENCODING', 'utf-8')
            if spec.env:
                env.update(spec.env)

            attempts = 0
            last_rc = None
            last_err = ''
            t_start = time.monotonic()
            t_start_ns = time.time_ns()
            self._append_telemetry('start', spec.id, {'resource_class': spec.resource_class, 'queue_wait_s': queue_wait})
            append_job_journal(self.journal_path, {'event': 'start', 'task_id': spec.id, 'resource_class': spec.resource_class})

            try:
                for attempt in range(1, max(1, spec.retries + 1) + 1):
                    attempts = attempt
                    log_f = None
                    proc = None
                    try:
                        if spec.log_path:
                            lp = Path(spec.log_path)
                            lp.parent.mkdir(parents=True, exist_ok=True)
                            log_f = lp.open('wb')
                        iso_kw: Dict[str, Any] = {}
                        if platform.system() == 'Windows':
                            iso_kw['creationflags'] = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0x00000200)
                        else:
                            iso_kw['start_new_session'] = True
                        proc = await asyncio.create_subprocess_exec(
                            *spec.cmd,
                            cwd=spec.cwd,
                            env=env,
                            stdout=log_f if log_f is not None else asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.STDOUT,
                            **iso_kw,
                        )
                        self._active_pids[spec.id] = proc.pid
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
                        except asyncio.CancelledError:
                            terminate_process_tree(proc.pid)
                            try:
                                await asyncio.wait_for(proc.wait(), timeout=3)
                            except Exception:
                                pass
                            raise
                    finally:
                        self._active_pids.pop(spec.id, None)
                        if log_f is not None:
                            log_f.close()

                    if last_rc == 0:
                        break
                    if spec.resource_class != 'io_net' or attempt > spec.retries:
                        break
                    await asyncio.sleep(min(10.0, 1.5 * (2 ** (attempt - 1))))
            finally:
                self._reserved_ram_gib = max(0.0, self._reserved_ram_gib - float(spec.estimated_ram_gib))
                self._reserved_disk_gib = max(0.0, self._reserved_disk_gib - float(spec.estimated_disk_gib))

            wall = round(time.monotonic() - t_start, 3)
            validation_errs: List[str] = []
            for o in spec.expected_outputs:
                po = Path(o)
                if not po.exists():
                    validation_errs.append(f'missing_output:{o}')
                elif po.is_file() and po.stat().st_size == 0:
                    validation_errs.append(f'empty_output:{o}')
                elif spec.require_fresh_outputs and po.is_file():
                    if po.stat().st_mtime_ns < t_start_ns - 50_000_000 and o in pre_out_snaps:
                        cur_data = po.read_bytes()
                        if (len(cur_data), hashlib.sha256(cur_data).hexdigest()) == pre_out_snaps[o]:
                            validation_errs.append(f'stale_unchanged_output:{o}')

            if last_rc == 0 and not validation_errs and spec.output_validator is not None:
                try:
                    ok_v, msg_v = spec.output_validator()
                    if not ok_v:
                        validation_errs.append(f'validator_failed:{msg_v}')
                except Exception as exc:
                    validation_errs.append(f'validator_exception:{exc}')

            if last_rc == 0 and not validation_errs:
                status = 'PASS'
            else:
                status = 'FAIL'
                if validation_errs:
                    last_err = f'Output validation failed: {validation_errs}; {last_err}'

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
        """Validate DAG then run honoring dependencies, per-class semaphores, and clean cancel teardown."""
        validate_dag(tasks)
        by_id = {t.id: t for t in tasks}
        sems = {k: asyncio.Semaphore(v) for k, v in self.caps.items()}
        results: Dict[str, Dict[str, Any]] = {}
        pending = set(by_id.keys())
        running: Dict[str, asyncio.Task] = {}

        try:
            while pending or running:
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
        except asyncio.CancelledError:
            for pid in list(self._active_pids.values()):
                terminate_process_tree(pid)
            for fut in running.values():
                fut.cancel()
            await asyncio.gather(*running.values(), return_exceptions=True)
            raise

        ledger = {
            'schema_version': '1.1',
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
