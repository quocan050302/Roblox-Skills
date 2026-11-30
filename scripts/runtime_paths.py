#!/usr/bin/env python3
"""Canonical cross-platform runtime path resolver, safe locking, atomic I/O,
path containment, Blender/GPU discovery, and process-tree helpers for
unified `roblox-animation` (Windows native + macOS + Linux; Antigravity + Codex).

Precedence for runtime root resolution:
  1. Explicit `override` argument (CLI `--runtime-root`)
  2. `BLOX_RUNTIME_ROOT` environment variable
  3. Validated machine-local host config (`host_config.json` outside Git)
  4. Platform default:
       - macOS (Darwin): ~/.local/share/roblox-animation-runtime
       - Windows:        %LOCALAPPDATA%/roblox-animation-runtime
       - Linux/other:    ${XDG_DATA_HOME:-~/.local/share}/roblox-animation-runtime
"""
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

IS_WINDOWS = (platform.system() == 'Windows') or (os.name == 'nt')
IS_MACOS = platform.system() == 'Darwin'
IS_LINUX = platform.system() == 'Linux'

WINDOWS_RESERVED_NAMES = {
    'CON', 'PRN', 'AUX', 'NUL',
    'COM1', 'COM2', 'COM3', 'COM4', 'COM5', 'COM6', 'COM7', 'COM8', 'COM9',
    'LPT1', 'LPT2', 'LPT3', 'LPT4', 'LPT5', 'LPT6', 'LPT7', 'LPT8', 'LPT9',
}

RUNTIME_SUBDIRS = (
    'music_packs',
    'music_packs/ncs',
    'music_packs/procedural',
    'sfx_packs',
    'user_imports',
    'audio_index',
    'beatmaps',
    'huggingface',
    'quarantine',
    'locks',
    'reports',
)


def host_config_dir() -> Path:
    """Machine-local configuration directory strictly outside any Git checkout."""
    if IS_WINDOWS:
        base = os.environ.get('APPDATA') or os.environ.get('LOCALAPPDATA')
        if base:
            return (Path(base) / 'roblox-animation').resolve()
        return (Path.home() / 'AppData' / 'Roaming' / 'roblox-animation').resolve()
    xdg_cfg = os.environ.get('XDG_CONFIG_HOME')
    if xdg_cfg and xdg_cfg.strip():
        return (Path(xdg_cfg).expanduser() / 'roblox-animation').resolve()
    return (Path.home() / '.config' / 'roblox-animation').resolve()


def host_config_path() -> Path:
    return host_config_dir() / 'host_config.json'


def load_host_config(path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(path) if path else host_config_path()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding='utf8'))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_host_config(data: Dict[str, Any], path: Optional[Path] = None) -> Path:
    p = Path(path) if path else host_config_path()
    payload = dict(data)
    payload.setdefault('schema_version', '1.0')
    payload['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    payload['host_os'] = platform.system()
    payload['host_arch'] = platform.machine()
    return write_atomic_json(p, payload)


def platform_default_runtime_root() -> Path:
    """Platform-native default runtime root preserving macOS ~/.local/share path."""
    if IS_MACOS:
        return (Path.home() / '.local' / 'share' / 'roblox-animation-runtime').resolve()
    if IS_WINDOWS:
        la = os.environ.get('LOCALAPPDATA')
        if la and la.strip():
            return (Path(la) / 'roblox-animation-runtime').resolve()
        return (Path.home() / 'AppData' / 'Local' / 'roblox-animation-runtime').resolve()
    xdg = os.environ.get('XDG_DATA_HOME')
    if xdg and xdg.strip():
        return (Path(xdg).expanduser() / 'roblox-animation-runtime').resolve()
    return (Path.home() / '.local' / 'share' / 'roblox-animation-runtime').resolve()


def _is_valid_configured_root(raw: Any) -> Optional[Path]:
    if not raw or not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    # Guard against stale foreign-OS paths transferred accidentally
    if IS_WINDOWS and s.startswith('/'):
        return None
    if not IS_WINDOWS and re.match(r'^[A-Za-z]:[\\/]', s):
        return None
    try:
        return Path(s).expanduser().resolve()
    except Exception:
        return None


def resolve_runtime_root(
    override: Optional[Any] = None,
    host_cfg: Optional[Dict[str, Any]] = None,
) -> Path:
    """Resolve the single canonical runtime root with deterministic precedence."""
    if override is not None and str(override).strip():
        return Path(str(override)).expanduser().resolve()
    env_rt = os.environ.get('BLOX_RUNTIME_ROOT')
    if env_rt and env_rt.strip():
        return Path(env_rt).expanduser().resolve()
    cfg = host_cfg if host_cfg is not None else load_host_config()
    cfg_rt = _is_valid_configured_root(cfg.get('runtime_root'))
    if cfg_rt is not None:
        return cfg_rt
    return platform_default_runtime_root()


def runtime_root_source(override: Optional[Any] = None, host_cfg: Optional[Dict[str, Any]] = None) -> str:
    if override is not None and str(override).strip():
        return 'cli_override'
    if os.environ.get('BLOX_RUNTIME_ROOT', '').strip():
        return 'env:BLOX_RUNTIME_ROOT'
    cfg = host_cfg if host_cfg is not None else load_host_config()
    if _is_valid_configured_root(cfg.get('runtime_root')) is not None:
        return 'host_config'
    return 'platform_default'


def resolve_hf_home(runtime_root_override: Optional[Any] = None) -> Path:
    env_hf = os.environ.get('HF_HOME')
    if env_hf and env_hf.strip():
        return Path(env_hf).expanduser().resolve()
    rt = resolve_runtime_root(runtime_root_override)
    rt_hf = rt / 'huggingface'
    user_hf = Path.home() / '.cache' / 'huggingface'
    if (rt_hf / 'hub' / 'models--hexgrad--Kokoro-82M').exists():
        return rt_hf.resolve()
    if (user_hf / 'hub' / 'models--hexgrad--Kokoro-82M').exists():
        return user_hf.resolve()
    if rt_hf.exists() or IS_WINDOWS:
        return rt_hf.resolve()
    return user_hf.resolve()


def candidate_hf_hub_dirs(runtime_root_override: Optional[Any] = None) -> List[Path]:
    """Ordered unique HuggingFace hub directories to inspect offline (zero network)."""
    rt = resolve_runtime_root(runtime_root_override)
    raw = []
    if os.environ.get('HUGGINGFACE_HUB_CACHE'):
        raw.append(Path(os.environ['HUGGINGFACE_HUB_CACHE']).expanduser())
    if os.environ.get('HF_HOME'):
        raw.append(Path(os.environ['HF_HOME']).expanduser() / 'hub')
    raw.extend([
        rt / 'huggingface' / 'hub',
        rt / 'codex-runtime' / 'huggingface' / 'hub',
        Path.home() / '.cache' / 'huggingface' / 'hub',
        Path.home() / '.local' / 'share' / 'roblox-animation-runtime' / 'huggingface' / 'hub',
        Path.home() / '.local' / 'share' / 'roblox-animation-runtime' / 'codex-runtime' / 'huggingface' / 'hub',
    ])
    out: List[Path] = []
    seen = set()
    for p in raw:
        try:
            rp = p.resolve()
        except Exception:
            rp = p
        key = str(rp).lower() if IS_WINDOWS else str(rp)
        if key not in seen:
            seen.add(key)
            out.append(rp)
    return out


def venv_python_path(venv_dir: Path) -> Path:
    v = Path(venv_dir)
    if IS_WINDOWS:
        win_py = v / 'Scripts' / 'python.exe'
        if win_py.is_file() or not (v / 'bin' / 'python').is_file():
            return win_py
    return v / 'bin' / 'python'


def discover_agent_skill_roots(agent: str = 'both') -> Dict[str, List[Path]]:
    """Discover real native skill directories for Antigravity and Codex without inventing conventions."""
    home = Path.home()
    anti_roots = [home / '.gemini' / 'config' / 'skills']
    codex_roots: List[Path] = []
    # Respect actual installed Codex roots: ~/.codex/skills (native Windows/Codex desktop)
    # and ~/.agents/skills (macOS / cross-agent standard)
    codex_home = Path(os.environ.get('CODEX_HOME', str(home / '.codex'))).expanduser()
    if (codex_home / 'skills').is_dir() or codex_home.is_dir():
        codex_roots.append(codex_home / 'skills')
    agents_skills = home / '.agents' / 'skills'
    if agents_skills.is_dir() or not codex_roots:
        if agents_skills not in codex_roots:
            codex_roots.append(agents_skills)
    if not IS_WINDOWS and agents_skills not in codex_roots:
        codex_roots.insert(0, agents_skills)

    res: Dict[str, List[Path]] = {}
    if agent in ('antigravity', 'both'):
        res['antigravity'] = anti_roots
    if agent in ('codex', 'both'):
        res['codex'] = codex_roots
    return res


def detect_blender(kit_dir: Optional[Path] = None, host_cfg: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Locate Blender 5.x/4.x executable portably across Windows, macOS, and Linux."""
    candidates: List[Optional[str]] = [os.environ.get('BLENDER')]
    if kit_dir is not None:
        cfg_p = Path(kit_dir) / 'config.json'
        if cfg_p.is_file():
            try:
                candidates.append(json.loads(cfg_p.read_text(encoding='utf8')).get('blender'))
            except Exception:
                pass
    hcfg = host_cfg if host_cfg is not None else load_host_config()
    if hcfg.get('blender'):
        candidates.append(str(hcfg['blender']))
    candidates.append(shutil.which('blender'))

    if IS_MACOS:
        candidates.extend([
            '/Applications/Blender.app/Contents/MacOS/Blender',
            '/opt/homebrew/bin/blender',
            '/usr/local/bin/blender',
        ])
    elif IS_WINDOWS:
        # Prefer newest installed Blender 5.x across per-user and system Blender Foundation roots
        bf_roots = [
            Path(os.environ.get('LOCALAPPDATA', '')) / 'Programs' / 'Blender Foundation',
            Path(r'C:\Program Files\Blender Foundation'),
            Path(r'C:\Program Files (x86)\Blender Foundation'),
        ]
        found_exes: List[Tuple[Tuple[int, ...], str]] = []
        for root in bf_roots:
            if not str(root) or not root.is_dir():
                continue
            for sub in root.iterdir():
                if not sub.is_dir():
                    continue
                exe = sub / 'blender.exe'
                if exe.is_file():
                    nums = tuple(int(x) for x in re.findall(r'\d+', sub.name)) or (0,)
                    found_exes.append((nums, str(exe)))
        found_exes.sort(key=lambda it: it[0], reverse=True)
        candidates.extend(p for _, p in found_exes)
        candidates.extend([
            r'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe',
            r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe',
        ])
    else:
        candidates.extend(['/usr/bin/blender', '/usr/local/bin/blender'])

    for p in candidates:
        if p and os.path.isfile(p):
            return str(Path(p).resolve())
    return None


def detect_gpu_info() -> Dict[str, Any]:
    """Best-effort honest GPU/accelerator telemetry across Windows, macOS, and Linux."""
    info: Dict[str, Any] = {
        'platform': platform.system(),
        'adapters': [],
        'cuda_available': False,
        'mps_available': False,
        'recommended_cycles_device': 'CPU',
    }
    try:
        import torch
        info['cuda_available'] = bool(torch.cuda.is_available())
        info['mps_available'] = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())
    except Exception:
        pass

    # Check nvidia-smi if present (never assumed)
    nv = shutil.which('nvidia-smi')
    if nv:
        try:
            r = subprocess.run(
                [nv, '--query-gpu=name,driver_version,memory.total,memory.free', '--format=csv,noheader'],
                capture_output=True, text=True, timeout=8,
            )
            if r.returncode == 0 and r.stdout.strip():
                for line in r.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(',')]
                    if parts:
                        info['adapters'].append({
                            'vendor': 'NVIDIA',
                            'name': parts[0],
                            'driver': parts[1] if len(parts) > 1 else '',
                            'vram_total': parts[2] if len(parts) > 2 else '',
                            'vram_free': parts[3] if len(parts) > 3 else '',
                        })
                if info['adapters']:
                    info['recommended_cycles_device'] = 'OPTIX_OR_CUDA'
        except Exception:
            pass

    if IS_WINDOWS and not info['adapters']:
        try:
            r = subprocess.run(
                ['powershell', '-NoProfile', '-Command',
                 'Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM | ConvertTo-Json -Compress'],
                capture_output=True, text=True, timeout=10,
            )
            if r.returncode == 0 and r.stdout.strip():
                raw = json.loads(r.stdout.strip())
                items = raw if isinstance(raw, list) else [raw]
                for it in items:
                    nm = str(it.get('Name') or '').strip()
                    if not nm:
                        continue
                    vend = 'NVIDIA' if 'nvidia' in nm.lower() else ('AMD' if 'amd' in nm.lower() or 'radeon' in nm.lower() else ('Intel' if 'intel' in nm.lower() else 'Unknown'))
                    ram_b = it.get('AdapterRAM')
                    vram_mb = round(int(ram_b) / (1024 * 1024)) if isinstance(ram_b, (int, float)) and ram_b > 0 else None
                    info['adapters'].append({
                        'vendor': vend,
                        'name': nm,
                        'driver': str(it.get('DriverVersion') or ''),
                        'vram_mb': vram_mb,
                    })
        except Exception:
            pass
    elif IS_MACOS:
        info['recommended_cycles_device'] = 'METAL' if info['mps_available'] else 'CPU'
    return info


def validate_relative_segment(name: str, reject_reserved_windows: bool = True) -> None:
    """Reject traversal, absolute paths, drive letters, NUL bytes, and Windows reserved device names."""
    if not name or '\x00' in name:
        raise ValueError(f'Empty or NUL path rejected: {name!r}')
    if name.startswith('/') or name.startswith('\\') or re.match(r'^[A-Za-z]:', name):
        raise ValueError(f'Absolute or drive-qualified path rejected: {name!r}')
    norm = name.replace('\\', '/')
    parts = [p for p in norm.split('/') if p not in ('', '.')]
    for seg in parts:
        if seg == '..':
            raise ValueError(f'Path traversal rejected: {name!r}')
        if any(ord(ch) < 32 for ch in seg):
            raise ValueError(f'Control character in path rejected: {name!r}')
        if reject_reserved_windows:
            stem = seg.split('.')[0].rstrip(' ').upper()
            if stem in WINDOWS_RESERVED_NAMES:
                raise ValueError(f'Windows reserved device name rejected: {name!r}')
            if seg.endswith('.') or seg.endswith(' '):
                raise ValueError(f'Trailing dot/space in path segment rejected: {name!r}')


def _norm_resolved_path(path: Path) -> Path:
    """Resolve path and normalize Windows extended-length prefix (`\\\\?\\C:\\...`) so relative_to stays consistent."""
    p = Path(path).resolve()
    if IS_WINDOWS:
        s = str(p)
        if s.startswith('\\\\?\\') and len(s) >= 6 and s[5] == ':':
            p = Path(s[4:])
    return p


def win_long_path(path: Path) -> Path:
    """Return extended-length `\\\\?\\` path on Windows when approaching 260-char MAX_PATH."""
    p = _norm_resolved_path(path)
    if IS_WINDOWS:
        s = str(p)
        if len(s) >= 240 and not s.startswith('\\\\?\\') and len(s) >= 3 and s[1] == ':':
            return Path('\\\\?\\' + s)
    return p


def ensure_within(path: Path, root: Path, reject_reserved_windows: bool = False) -> Path:
    """Resolve symlinks/junctions on both path and root and enforce strict canonical containment."""
    r = _norm_resolved_path(root)
    p = _norm_resolved_path(path)
    try:
        rel = p.relative_to(r)
    except ValueError as exc:
        raise PermissionError(f'Path escape rejected: {p} is outside root {r}') from exc
    if reject_reserved_windows and str(rel) not in ('', '.'):
        validate_relative_segment(rel.as_posix(), reject_reserved_windows=True)
    return p


def atomic_replace(src: Path, dst: Path, retries: int = 10, base_delay: float = 0.04) -> None:
    """Windows-safe atomic replace with bounded retries for AV/indexer transient locks."""
    s = Path(src)
    d = Path(dst)
    last_err: Optional[OSError] = None
    for attempt in range(max(1, retries)):
        try:
            os.replace(s, d)
            return
        except PermissionError as exc:
            last_err = exc
            if not IS_WINDOWS or attempt == retries - 1:
                raise
            time.sleep(base_delay * (attempt + 1))
        except OSError as exc:
            last_err = exc
            winerr = getattr(exc, 'winerror', None)
            if IS_WINDOWS and winerr in (5, 32, 33) and attempt < retries - 1:
                time.sleep(base_delay * (attempt + 1))
                continue
            raise
    if last_err is not None:
        raise last_err


def write_atomic_json(path: Path, payload: Any, indent: int = 2, sort_keys: bool = False) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f'.{p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}'
    data = json.dumps(payload, indent=indent, sort_keys=sort_keys, ensure_ascii=False).encode('utf8')
    try:
        with open(tmp, 'wb') as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        atomic_replace(tmp, p)
        return p
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_atomic_text(path: Path, text: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f'.{p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}'
    try:
        with open(tmp, 'wb') as fh:
            fh.write(text.encode('utf8'))
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        atomic_replace(tmp, p)
        return p
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


@contextmanager
def file_lock(lock_path: Path, timeout_s: float = 120.0):
    """Cross-platform exclusive cross-process lock (msvcrt on Windows, fcntl on POSIX)."""
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    owner_p = lp.with_suffix(lp.suffix + '.owner.json')

    if IS_WINDOWS:
        import msvcrt
        fh = open(lp, 'a+b')
        try:
            # Ensure lock file has at least 1 byte so byte-range locking works consistently
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b' ')
                fh.flush()
            deadline = time.monotonic() + float(timeout_s)
            delay = 0.02
            locked = False
            while True:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        owner_hint = ''
                        try:
                            if owner_p.is_file():
                                owner_hint = f' (owner={owner_p.read_text(encoding="utf8")[:160]})'
                        except Exception:
                            pass
                        raise TimeoutError(f'Timed out waiting for lock {lp}{owner_hint}')
                    time.sleep(delay)
                    delay = min(0.25, delay * 1.5)
            try:
                write_atomic_json(owner_p, {
                    'pid': os.getpid(),
                    'host': platform.node(),
                    'acquired_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                })
            except Exception:
                pass
            yield
        finally:
            try:
                if owner_p.exists():
                    owner_p.unlink(missing_ok=True)
            except Exception:
                pass
            if 'locked' in locals() and locked:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            fh.close()
    else:
        import fcntl
        fh = open(lp, 'a+', encoding='utf8')
        try:
            deadline = time.monotonic() + float(timeout_s)
            delay = 0.02
            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f'Timed out waiting for lock {lp}')
                    time.sleep(delay)
                    delay = min(0.25, delay * 1.5)
            try:
                write_atomic_json(owner_p, {
                    'pid': os.getpid(),
                    'host': platform.node(),
                    'acquired_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                })
            except Exception:
                pass
            yield
        finally:
            try:
                if owner_p.exists():
                    owner_p.unlink(missing_ok=True)
            except Exception:
                pass
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()


def popen_isolated_kwargs() -> Dict[str, Any]:
    """Return subprocess.Popen kwargs creating an isolated killable process group on all OSes."""
    if IS_WINDOWS:
        return {'creationflags': getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0x00000200)}
    return {'start_new_session': True}


def terminate_process_tree(procs: List[subprocess.Popen], grace_s: float = 3.0) -> None:
    """Terminate subprocesses and their child process trees cleanly on Windows and POSIX."""
    if IS_WINDOWS:
        for p in procs:
            if p.poll() is None:
                try:
                    subprocess.run(
                        ['taskkill', '/F', '/T', '/PID', str(p.pid)],
                        capture_output=True, text=True, timeout=10, check=False,
                    )
                except Exception:
                    try:
                        p.kill()
                    except OSError:
                        pass
        deadline = time.monotonic() + grace_s
        for p in procs:
            while p.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            if p.poll() is None:
                try:
                    p.kill()
                except OSError:
                    pass
        return

    for p in procs:
        if p.poll() is None:
            try:
                if hasattr(os, 'killpg'):
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                else:
                    p.terminate()
            except OSError:
                pass
    deadline = time.monotonic() + grace_s
    for p in procs:
        while p.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if p.poll() is None:
            try:
                if hasattr(os, 'killpg'):
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                else:
                    p.kill()
            except OSError:
                pass


def create_directory_junction(link_path: Path, target_path: Path) -> str:
    """Create a native directory link without admin/Developer Mode (NTFS junction on Windows, symlink on POSIX)."""
    lp = Path(link_path)
    tp = Path(target_path).resolve()
    if not tp.is_dir():
        raise FileNotFoundError(f'Directory link target does not exist: {tp}')
    lp.parent.mkdir(parents=True, exist_ok=True)
    if IS_WINDOWS:
        # Remove existing junction/symlink only (never recursively delete real directories!)
        if lp.exists() or lp.is_symlink():
            if is_reparse_point(lp):
                os.rmdir(lp)
            else:
                raise FileExistsError(f'Refusing to replace non-link directory: {lp}')
        r = subprocess.run(
            ['cmd', '/c', 'mklink', '/J', str(lp), str(tp)],
            capture_output=True, text=True, check=False,
        )
        if r.returncode != 0:
            raise OSError(f'Failed to create NTFS junction {lp} -> {tp}: {r.stderr or r.stdout}')
        return 'ntfs_junction'
    if lp.is_symlink():
        lp.unlink()
    elif lp.exists():
        raise FileExistsError(f'Refusing to replace non-link path: {lp}')
    os.symlink(str(tp), str(lp), target_is_directory=True)
    return 'posix_symlink'


def is_reparse_point(path: Path) -> bool:
    """Return True if path is a symlink or Windows NTFS junction/reparse point."""
    p = Path(path)
    if p.is_symlink():
        return True
    if IS_WINDOWS:
        try:
            st = os.lstat(p)
            return bool(getattr(st, 'st_file_attributes', 0) & 0x0400)  # FILE_ATTRIBUTE_REPARSE_POINT
        except OSError:
            return False
    return False


def remove_link_only(path: Path) -> bool:
    """Safely unlink a symlink or NTFS junction without touching target contents."""
    p = Path(path)
    if p.is_symlink():
        p.unlink()
        return True
    if IS_WINDOWS and is_reparse_point(p):
        os.rmdir(p)
        return True
    return False


def to_portable_relpath(path: Path, root: Path) -> str:
    """Convert an absolute path inside `root` into a portable forward-slash relative path."""
    p = ensure_within(Path(path), Path(root))
    return p.relative_to(Path(root).resolve()).as_posix()


def from_portable_relpath(rel_path: str, root: Path) -> Path:
    """Re-derive an absolute path from a portable forward-slash relative path inside `root`."""
    validate_relative_segment(rel_path, reject_reserved_windows=False)
    return ensure_within(Path(root).resolve() / Path(*rel_path.replace('\\', '/').split('/')), Path(root))


def ensure_runtime_layout(runtime_root_override: Optional[Any] = None) -> Path:
    rt = resolve_runtime_root(runtime_root_override)
    rt.mkdir(parents=True, exist_ok=True)
    for sub in RUNTIME_SUBDIRS:
        (rt / Path(*sub.split('/'))).mkdir(parents=True, exist_ok=True)
    return rt


if __name__ == '__main__':
    print(json.dumps({
        'os': platform.system(),
        'arch': platform.machine(),
        'runtime_root': str(resolve_runtime_root()),
        'runtime_root_source': runtime_root_source(),
        'host_config_path': str(host_config_path()),
        'hf_home': str(resolve_hf_home()),
        'blender': detect_blender(),
        'gpu': detect_gpu_info(),
        'agent_skill_roots': {k: [str(p) for p in v] for k, v in discover_agent_skill_roots().items()},
    }, indent=2))
