#!/usr/bin/env python3
"""Unified environment, resource, license, and engine-identity preflight check
for `roblox-animation` (Antigravity + Codex)."""
import argparse
import importlib.metadata as importlib_metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPTS_DIR.parent
KIT_DIR = SKILL_DIR / 'kit'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import engine_info


def detect_blender():
    cfg = KIT_DIR / 'config.json'
    candidates = [
        os.environ.get('BLENDER'),
        json.loads(cfg.read_text(encoding='utf8')).get('blender') if cfg.exists() else None,
        shutil.which('blender'),
        '/Applications/Blender.app/Contents/MacOS/Blender',
        r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe',
    ]
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None


def memory_info_gb():
    """Cross-platform accurate total & available RAM in GiB (macOS, Linux, Windows)."""
    sys_name = platform.system()
    total_gb, avail_gb = None, None
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total / (1024 ** 3), vm.available / (1024 ** 3)
    except Exception:
        pass
    try:
        if sys_name == 'Darwin':
            total_b = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True).strip())
            total_gb = total_b / (1024 ** 3)
            vm = subprocess.check_output(['vm_stat'], text=True)
            m_ps = re.search(r'page size of (\d+) bytes', vm)
            page = int(m_ps.group(1)) if m_ps else 16384
            pages = {}
            for line in vm.splitlines():
                m = re.match(r'^([^:]+):\s+(\d+)\.', line)
                if m:
                    pages[m.group(1).strip()] = int(m.group(2))
            avail_pages = (
                pages.get('Pages free', 0)
                + pages.get('Pages inactive', 0)
                + pages.get('Pages speculative', 0)
                + pages.get('Pages purgeable', 0)
            )
            avail_gb = (avail_pages * page) / (1024 ** 3)
        elif sys_name == 'Linux' and os.path.exists('/proc/meminfo'):
            info = {}
            for line in open('/proc/meminfo', encoding='utf8'):
                k, v = line.split(':', 1)
                info[k.strip()] = int(v.strip().split()[0]) * 1024
            total_gb = info.get('MemTotal', 0) / (1024 ** 3)
            avail_gb = info.get('MemAvailable', 0) / (1024 ** 3)
        elif sys_name == 'Windows':
            import ctypes
            class M(ctypes.Structure):
                _fields_ = [('l', ctypes.c_ulong), ('m', ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ('t', 'a', 'tp', 'ap', 'tv', 'av', 'x')
                ]
            m = M(); m.l = ctypes.sizeof(M)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            total_gb = m.t / (1024 ** 3)
            avail_gb = m.a / (1024 ** 3)
    except Exception:
        pass
    return total_gb, avail_gb


def recommended_procs(avail_gb, total_gb, per_proc_gb=4.0, max_procs=3):
    cpu = os.cpu_count() or 2
    cap = 2 if (platform.system() == 'Darwin' and total_gb and total_gb <= 18.0) else max_procs
    usable = (avail_gb - 2.0) if avail_gb is not None else 4.0
    return max(1, min(cap, int(usable // per_proc_gb) if usable > 0 else 1, max(1, cpu // 2)))


def check_pkg(mod):
    try:
        m = __import__(mod)
        return getattr(m, '__version__', 'installed')
    except Exception as e:
        return f'MISSING ({e.__class__.__name__})'


def collect_package_licenses():
    out = []
    for dist in importlib_metadata.distributions():
        meta = dist.metadata
        if not meta or not meta.get('Name'):
            continue
        lic = meta.get('License-Expression') or meta.get('License') or ''
        if not lic:
            lic = ', '.join(
                c.split('::')[-1].strip()
                for c in (meta.get_all('Classifier') or [])
                if c.startswith('License ::')
            )
        out.append({'name': meta['Name'], 'version': dist.version, 'license': lic[:180]})
    return sorted(out, key=lambda x: x['name'].lower())


def main():
    ap = argparse.ArgumentParser(description='Unified roblox-animation environment preflight')
    ap.add_argument('--json', action='store_true', help='Print full JSON report')
    ap.add_argument('--write-licenses', help='Write installed Python package license inventory JSON to path')
    args = ap.parse_args()

    eng = engine_info.collect_engine_info(invoked_file=__file__)
    report = {
        'engine': eng,
        'skill_dir': str(SKILL_DIR),
        'kit_exists': KIT_DIR.is_dir(),
        'assets_ok': (KIT_DIR / 'assets' / 'textures' / 'asphalt_02').is_dir()
                     and (KIT_DIR / 'assets' / 'brand' / 'fonts' / 'LilitaOne-Regular.ttf').is_file(),
        'os': f'{platform.system()} {platform.release()} ({platform.machine()})',
        'python': sys.version.split()[0],
        'python_exe': sys.executable,
    }
    bl = detect_blender()
    report['blender'] = bl
    if bl:
        try:
            out = subprocess.check_output([bl, '--version'], text=True, stderr=subprocess.STDOUT)
            report['blender_version'] = out.splitlines()[0].strip()
        except Exception as e:
            report['blender_version'] = f'ERROR: {e}'
    else:
        report['blender_version'] = None

    for tool in ('ffmpeg', 'ffprobe'):
        p = shutil.which(tool)
        report[tool] = p
        if p:
            try:
                out = subprocess.check_output([p, '-version'], text=True, stderr=subprocess.STDOUT)
                report[f'{tool}_version'] = out.splitlines()[0].strip()
            except Exception:
                report[f'{tool}_version'] = 'unknown'

    pkgs = {}
    for mod in ('numpy', 'scipy', 'PIL', 'kokoro', 'soundfile', 'torch', 'spacy', 'en_core_web_sm'):
        pkgs[mod] = check_pkg(mod)
    report['packages'] = pkgs

    try:
        import torch
        report['torch_mps'] = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())
        report['torch_cuda'] = bool(torch.cuda.is_available())
    except Exception:
        report['torch_mps'] = False
        report['torch_cuda'] = False

    hf_root = Path(os.environ.get('HF_HOME', Path.home() / '.cache' / 'huggingface'))
    hf_cache = hf_root / 'hub' / 'models--hexgrad--Kokoro-82M'
    report['hf_home'] = str(hf_root)
    report['kokoro_cached'] = hf_cache.exists()

    # Shared canonical audio runtime inventory summary (non-destructive, zero network)
    rt_root = Path(eng.get('blox_runtime_root') or (Path.home() / '.local' / 'share' / 'roblox-animation-runtime'))
    audio_summary = {
        'runtime_root': str(rt_root),
        'runtime_root_exists': rt_root.is_dir(),
        'music_ncs_files': len(list((rt_root / 'music_packs' / 'ncs').glob('*.mp3'))) if (rt_root / 'music_packs' / 'ncs').is_dir() else 0,
        'beatmaps_cached': len(list((rt_root / 'beatmaps').glob('*.json'))) if (rt_root / 'beatmaps').is_dir() else 0,
        'sfx_packs_present': sorted(p.name for p in (rt_root / 'sfx_packs').iterdir() if p.is_dir()) if (rt_root / 'sfx_packs').is_dir() else [],
        'user_meme_inventory': None,
    }
    meme_inv_p = rt_root / 'audio_index' / 'user_meme_inventory.json'
    if meme_inv_p.is_file():
        try:
            mi = json.loads(meme_inv_p.read_text(encoding='utf8'))
            recs = mi.get('records') or []
            audio_summary['user_meme_inventory'] = {
                'imported_count': len(recs),
                'decode_valid': sum(1 for r in recs if r.get('decode_ok')),
                'rights_cleared': sum(1 for r in recs if r.get('rights_status') == 'RIGHTS_CLEARED'),
                'promoted': sum(1 for r in recs if r.get('promoted_to_production')),
            }
        except Exception:
            audio_summary['user_meme_inventory'] = {'error': 'unreadable'}
    report['audio_runtime'] = audio_summary

    total_gb, avail_gb = memory_info_gb()
    du = shutil.disk_usage(str(SKILL_DIR))
    report['ram_total_gb'] = round(total_gb, 2) if total_gb is not None else None
    report['ram_available_gb'] = round(avail_gb, 2) if avail_gb is not None else None
    report['disk_free_gb'] = round(du.free / (1024 ** 3), 2)
    report['recommended_blender_procs'] = recommended_procs(avail_gb, total_gb)

    if args.write_licenses:
        lic_data = collect_package_licenses()
        Path(args.write_licenses).write_text(json.dumps(lic_data, indent=2), encoding='utf8')
        report['licenses_written'] = {'path': args.write_licenses, 'count': len(lic_data)}

    required_ok = (
        report['kit_exists']
        and report['assets_ok']
        and bool(report['blender'])
        and bool(report['ffmpeg'])
        and bool(report['ffprobe'])
        and not any(str(pkgs[m]).startswith('MISSING') for m in ('numpy', 'scipy', 'PIL'))
    )
    voice_ok = not any(str(pkgs[m]).startswith('MISSING') for m in ('kokoro', 'soundfile', 'en_core_web_sm'))
    report['status'] = 'PASS' if (required_ok and voice_ok) else ('DEGRADED_NO_VOICE' if required_ok else 'FAIL')

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"[doctor] Status: {report['status']}")
        print(
            f"[doctor] Engine: adapter={eng['agent_adapter']} branch={eng['git_branch']} "
            f"commit={str(eng['git_commit'])[:12]} sha256={eng['engine_sha256'][:16]}"
        )
        print(f"[doctor] OS: {report['os']} | Python: {report['python']} ({report['python_exe']})")
        print(f"[doctor] Blender: {report['blender_version']} ({report['blender']})")
        print(f"[doctor] FFmpeg: {report.get('ffmpeg_version')} | FFprobe: {bool(report['ffprobe'])}")
        print(
            f"[doctor] RAM: {report['ram_available_gb']}/{report['ram_total_gb']} GiB avail | "
            f"Disk free: {report['disk_free_gb']} GiB | Safe Blender workers: {report['recommended_blender_procs']}"
        )
        print(
            f"[doctor] Kokoro cached: {report['kokoro_cached']} ({report['hf_home']}) | "
            f"MPS: {report['torch_mps']} | CUDA: {report['torch_cuda']}"
        )
        ar = report['audio_runtime']
        print(
            f"[doctor] Audio runtime: {ar['runtime_root']} | NCS MP3s: {ar['music_ncs_files']} | "
            f"Beatmaps: {ar['beatmaps_cached']} | SFX packs: {len(ar['sfx_packs_present'])} | "
            f"User memes: {ar['user_meme_inventory']}"
        )
        print(f"[doctor] Packages: {json.dumps(pkgs)}")
    sys.exit(0 if required_ok else 1)


if __name__ == '__main__':
    main()
