"""Beta Version Blox Studio: one command from a shot list to a finished video.

  python kit/run.py projects/<name>                 # shots -> voice -> compile -> stills (look first)
  python kit/run.py projects/<name> render post     # full render (parallel) -> captions, music, mp4
  python kit/run.py projects/<name> all             # everything in one go

Stages: shots voice compile stills render post
  shots    runs <project>/shots.py, which writes timed.json (and placeholder word times)
  voice    Kokoro TTS reads each shot's text -> vo.wav + words.json, and stretches shots to fit the voice
           (installs Kokoro into this Python the first time if it's missing; skipped when you brought your own
           vo.wav + words.json, or with BLOX_NO_VOICE=1)
  compile  Blender builds the scene, keys every frame and checks that no two characters overlap
  stills   one draft frame per shot -> <project>/stills_sheet.jpg (check the look before the full render)
  render   all frames, on several Blender processes at once (count picked from free RAM)
  post     captions, coded music and sound effects, branding -> <project>/out/<name>.mp4

Blender: set BLENDER to blender.exe, or put the path in kit/config.json {"blender": "..."}, or have it on PATH.
"""
import json, math, os, platform, re, shutil, subprocess, sys, time

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
KIT = os.path.dirname(os.path.abspath(__file__))
BLOX = os.path.join(KIT, 'blox')
FPS = 30
PER_PROC_GB, MAX_PROCS = 4.0, 3


def blender():
    cfg = os.path.join(KIT, 'config.json')
    for p in (os.environ.get('BLENDER'), json.load(open(cfg)).get('blender') if os.path.exists(cfg) else None,
              shutil.which('blender'), '/Applications/Blender.app/Contents/MacOS/Blender',
              r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'):
        if p and os.path.exists(p): return p
    sys.exit('Blender not found: set BLENDER or kit/config.json {"blender": "C:/.../blender.exe"}')


def sh(cmd, log=None, **kw):
    print('>>', ' '.join(map(str, cmd))[:150], flush=True); t = time.time()
    if log:
        with open(log, 'w', encoding='utf8') as f: r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, **kw)
    else: r = subprocess.run(cmd, **kw)
    if r.returncode: sys.exit(f'failed ({r.returncode}) {log or ""}')
    print(f'   {time.time() - t:.0f} s', flush=True)


def free_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 30
    except Exception:
        pass
    try:
        if platform.system() == 'Darwin':
            vm = subprocess.check_output(['vm_stat'], text=True)
            m_ps = re.search(r'page size of (\d+) bytes', vm)
            page = int(m_ps.group(1)) if m_ps else 16384
            pages = {}
            for line in vm.splitlines():
                m = re.match(r'^([^:]+):\s+(\d+)\.', line)
                if m: pages[m.group(1).strip()] = int(m.group(2))
            avail = sum(pages.get(k, 0) for k in ('Pages free', 'Pages inactive', 'Pages speculative', 'Pages purgeable'))
            return (avail * page) / 2 ** 30
        if platform.system() == 'Linux' and os.path.exists('/proc/meminfo'):
            for line in open('/proc/meminfo', encoding='utf8'):
                if line.startswith('MemAvailable:'):
                    return (int(line.split()[1]) * 1024) / 2 ** 30
        import ctypes
        class M(ctypes.Structure):
            _fields_ = [('l', ctypes.c_ulong), ('m', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ('t', 'a', 'tp', 'ap', 'tv', 'av', 'x')]
        m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.a / 2 ** 30
    except Exception:
        return 8.0


def has_voice():
    import importlib, importlib.util
    importlib.invalidate_caches()
    try: return all(importlib.util.find_spec(m) is not None for m in ('kokoro', 'soundfile'))
    except Exception: return False


def ensure_voice():
    """Kokoro reads the lines aloud. If it's missing, install it once into this same Python (about 2 GB, CPU is fine)."""
    if has_voice(): return True
    req = os.path.join(KIT, 'requirements-voice.txt')
    if os.environ.get('BLOX_NO_VOICE') == '1':
        print('   BLOX_NO_VOICE=1: no voice, captions and music only'); return False
    print('   Voice (Kokoro TTS) is not installed in this Python. Installing it now, one time only (about 2 GB)...', flush=True)
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', req])
    if r.returncode == 0 and has_voice():
        print('   Voice installed.'); return True
    bar = '!' * 78
    print(f'\n{bar}\n  NO VOICE: Kokoro could not be installed, so this video will have captions and music only.\n'
          f'  Fix it, then run the voice step again:\n    "{sys.executable}" -m pip install -r "{req}"\n'
          f'  (set BLOX_NO_VOICE=1 to skip the voice on purpose)\n{bar}\n', flush=True)
    return False


def procs():
    if os.environ.get('BLOX_PROCS'):
        return max(1, min(MAX_PROCS, int(os.environ['BLOX_PROCS'])))
    return max(1, min(MAX_PROCS, int((free_gb() - 2) // PER_PROC_GB), max(1, (os.cpu_count() or 2) // 2)))


def placeholder_words(spec):
    """No voice yet: spread each shot's caption words evenly across the shot."""
    out = []
    for s in spec['shots']:
        ws = [w for w in s['text'].split() if not w.startswith('(')]
        if not ws: continue
        d = (s['t1'] - s['t0']) * 0.9 / len(ws)
        for i, w in enumerate(ws): out.append([w, round(s['t0'] + i * d, 3), round(s['t0'] + (i + 1) * d, 3)])
    return out


class Project:
    def __init__(s, d): s.d = os.path.abspath(d); s.name = os.path.basename(s.d)
    def p(s, *a): return os.path.join(s.d, *a)
    def spec(s): return json.load(open(s.p('timed.json'), encoding='utf8'))
    def cuts(s):
        sp = s.spec(); return [round(x['t0'] * FPS) for x in sp['shots']] + [math.ceil(sp['dur'] * FPS)]

    def own_voice(s):  # the user's own recording (not one Kokoro made)
        return os.path.exists(s.p('vo.wav')) and os.path.exists(s.p('words.json')) and not os.path.exists(s.p('.voice_kokoro'))

    def shots(s):
        sh([sys.executable, s.p('shots.py')], cwd=s.d)
        if not s.own_voice():
            json.dump(placeholder_words(s.spec()), open(s.p('words.json'), 'w', encoding='utf8'))
            print('   words.json: placeholder timings (the voice step replaces them)')

    def voice(s):
        if s.own_voice(): print('   your own vo.wav + words.json: kept'); return
        if not ensure_voice():
            for f in ('vo.wav', '.voice_kokoro'):
                if os.path.exists(s.p(f)): os.remove(s.p(f))
            return
        sh([sys.executable, os.path.join(BLOX, 'voice.py'), s.d], log=s.p('voice.log'))
        print('  ', open(s.p('voice.log'), encoding='utf8').read().strip().splitlines()[-1])

    def compile(s):
        sh([blender(), '-b', '--factory-startup', '--python-exit-code', '1', '-P', os.path.join(BLOX, 'compile.py'), '--', s.d], log=s.p('compile.log'))
        n = len([x for x in open(s.p('clash.txt')).read().split('\n') if x.strip()])
        print('   clash frames', n, '(characters overlapping; 0 is the goal; see clash.txt)')

    def stills(s):
        c = s.cuts(); fr = [min(a + max(1, int((b - a) * 0.4)), b - 1) for a, b in zip(c, c[1:])]
        if os.path.isdir(s.p('stills')): shutil.rmtree(s.p('stills'))
        sh([sys.executable, os.path.join(BLOX, 'render_par.py'), s.d, str(procs()), '--frames', ','.join(map(str, fr)), '--out', 'stills'])
        from PIL import Image, ImageDraw
        wide = os.environ.get('BLOX_ASPECT', '9:16') == '16:9'
        W, H, cols = (384, 216, 4) if wide else (216, 384, 6); rows = -(-len(fr) // cols); S = Image.new('RGB', (W * cols, H * rows), (12, 14, 20))
        sp = s.spec()
        for i, f in enumerate(fr):
            p = s.p('stills', f'{f:05d}.jpg')
            if not os.path.exists(p): continue
            im = Image.open(p).convert('RGB').resize((W, H)); d = ImageDraw.Draw(im)
            d.rectangle((0, 0, W, 16), fill=(0, 0, 0)); d.text((3, 2), f'{i} {sp["shots"][i]["text"][:28]}', fill=(255, 220, 0))
            S.paste(im, ((i % cols) * W, (i // cols) * H))
        S.save(s.p('stills_sheet.jpg')); print('   ->', s.p('stills_sheet.jpg'))

    def render(s):
        if os.path.isdir(s.p('frames')): shutil.rmtree(s.p('frames'))
        sh([sys.executable, os.path.join(BLOX, 'render_par.py'), s.d, str(procs())], log=s.p('render.log'))
        print('  ', open(s.p('render.log')).read().strip().split('\n')[-1])

    def post(s):
        sh([sys.executable, os.path.join(BLOX, 'post.py'), s.d], log=s.p('post.log'))
        print('   ->', s.p('out', s.name + '.mp4'))
        if not os.path.exists(s.p('vo.wav')):
            print('   NOTE: no vo.wav, so this video has no voice. Run the voice step (it installs Kokoro), then compile, render, post.')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    # Forward CLI invocations to the canonical unified runner (`scripts/run.py`)
    # so Antigravity, Codex, and direct `kit/run.py` callers share identical manifests & defaults.
    from pathlib import Path
    _scripts = Path(__file__).resolve().parents[1] / 'scripts'
    if str(_scripts) not in sys.path:
        sys.path.insert(0, str(_scripts))
    import run as _canonical_run
    _canonical_run.main(sys.argv[1:], invoked_file=__file__)
