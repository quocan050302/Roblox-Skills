#!/usr/bin/env python3
"""Antigravity Global Skill Runner for `roblox-animation`.

Supports:
  - Full production pipeline: shots -> voice -> compile -> stills -> render -> post -> verify
  - Both 9:16 (1080x1920) and 16:9 (1920x1080)
  - Captions OFF by default (--captions to opt in)
  - Clean branding OFF by default (--branding for upstream Beta Version look)
  - Checkpoint & resume ON by default (--clean-frames to force full re-render)
  - Accurate cross-platform RAM detection and bounded Blender/post worker counts
  - HF_HUB_DISABLE_XET=1 to prevent HuggingFace Xet network stalls
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[1]
KIT = SKILL_DIR / 'kit'
BLOX = KIT / 'blox'
SCRIPTS = SKILL_DIR / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import doctor

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
FPS = 30


def sh(cmd, log=None, env=None, cwd=None):
    print('>>', ' '.join(map(str, cmd))[:170], flush=True)
    t = time.time()
    if log:
        with open(log, 'w', encoding='utf8') as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd)
    else:
        r = subprocess.run(cmd, env=env, cwd=cwd)
    if r.returncode:
        tail = ''
        if log and os.path.exists(log):
            tail = '\n' + open(log, encoding='utf8', errors='replace').read()[-800:]
        sys.exit(f'Stage failed (rc={r.returncode}) {log or ""}{tail}')
    print(f'   {time.time() - t:.1f} s', flush=True)


def placeholder_words(spec):
    out = []
    for s in spec['shots']:
        ws = [w for w in s.get('text', '').split() if not w.startswith('(')]
        if not ws:
            continue
        d = (s['t1'] - s['t0']) * 0.9 / len(ws)
        for i, w in enumerate(ws):
            out.append([w, round(s['t0'] + i * d, 3), round(s['t0'] + (i + 1) * d, 3)])
    return out


class Runner:
    def __init__(self, proj_dir, args):
        self.d = os.path.abspath(proj_dir)
        self.name = os.path.basename(self.d.rstrip('/\\'))
        self.args = args
        self.blender = doctor.detect_blender()
        if not self.blender:
            sys.exit('Blender not found: install Blender 5.x or set BLENDER env var')
        total_gb, avail_gb = doctor.memory_info_gb()
        auto_procs = doctor.recommended_procs(avail_gb, total_gb)
        self.procs = max(1, min(3, args.procs if args.procs else auto_procs))
        self.post_workers = max(1, min(os.cpu_count() or 2, args.post_workers))
        self.env = os.environ.copy()
        self.env['BLENDER'] = self.blender
        self.env['HF_HUB_DISABLE_XET'] = '1'
        self.env['BLOX_ASPECT'] = args.aspect
        self.env['BLOX_RES_PERCENT'] = str(args.res_percent)
        self.env['BLOX_SAMPLES'] = str(args.samples)
        self.env['BLOX_CAPTIONS'] = '1' if args.captions else '0'
        self.env['BLOX_BRANDING'] = '1' if args.branding else '0'
        self.env['BLOX_POST_WORKERS'] = str(self.post_workers)

    def p(self, *parts):
        return os.path.join(self.d, *parts)

    def spec(self):
        return json.load(open(self.p('timed.json'), encoding='utf8'))

    def cuts(self):
        sp = self.spec()
        return [round(x['t0'] * FPS) for x in sp['shots']] + [math.ceil(sp['dur'] * FPS)]

    def shots(self):
        sh([sys.executable, self.p('shots.py')], cwd=self.d, env=self.env)
        own = os.path.exists(self.p('vo.wav')) and os.path.exists(self.p('words.json')) and not os.path.exists(self.p('.voice_kokoro'))
        if not own:
            json.dump(placeholder_words(self.spec()), open(self.p('words.json'), 'w', encoding='utf8'))
            print('   words.json: placeholder timings (replaced by voice stage)', flush=True)

    def voice(self):
        if self.args.no_voice:
            print('   --no-voice: skipping TTS', flush=True)
            return
        cmd = [sys.executable, str(SCRIPTS / 'voice_adapters.py'), self.d,
               '--backend', self.args.voice_backend, '--device', self.args.voice_device]
        if self.args.no_tighten:
            cmd.append('--no-tighten')
        if self.args.external_voice_cmd:
            cmd += ['--external-cmd', self.args.external_voice_cmd]
        sh(cmd, log=self.p('voice.log'), env=self.env)
        lines = open(self.p('voice.log'), encoding='utf8').read().strip().splitlines()
        if lines:
            print('  ', lines[-1], flush=True)

    def compile(self):
        sh([self.blender, '-b', '--factory-startup', '-P', str(BLOX / 'compile.py'), '--', self.d],
           log=self.p('compile.log'), env=self.env)
        n = len([x for x in open(self.p('clash.txt'), encoding='utf8').read().splitlines() if x.strip()])
        print(f'   clash frames: {n} (0 is the goal; see clash.txt)', flush=True)

    def stills(self):
        c = self.cuts()
        fr = [min(a + max(1, int((b - a) * 0.45)), b - 1) for a, b in zip(c, c[1:])]
        if os.path.isdir(self.p('stills')):
            shutil.rmtree(self.p('stills'))
        sh([sys.executable, str(BLOX / 'render_par.py'), self.d, str(self.procs),
            '--frames', ','.join(map(str, fr)), '--out', 'stills'], env=self.env)
        from PIL import Image, ImageDraw
        sp = self.spec()
        is_wide = self.args.aspect == '16:9'
        W, H, cols = (384, 216, 4) if is_wide else (216, 384, 6)
        rows = math.ceil(len(fr) / cols)
        sheet = Image.new('RGB', (W * cols, H * rows), (12, 14, 20))
        for i, f in enumerate(fr):
            fp = self.p('stills', f'{f:05d}.jpg')
            if not os.path.exists(fp):
                continue
            im = Image.open(fp).convert('RGB').resize((W, H), Image.LANCZOS)
            dr = ImageDraw.Draw(im)
            dr.rectangle((0, 0, W, 18), fill=(0, 0, 0))
            dr.text((4, 3), f'{i} {sp["shots"][i]["text"][:28]}', fill=(255, 220, 0))
            sheet.paste(im, ((i % cols) * W, (i // cols) * H))
        sheet.save(self.p('stills_sheet.jpg'), quality=92)
        print('   ->', self.p('stills_sheet.jpg'), flush=True)

    def render(self):
        if self.args.clean_frames and os.path.isdir(self.p('frames')):
            shutil.rmtree(self.p('frames'))
        cmd = [sys.executable, str(BLOX / 'render_par.py'), self.d, str(self.procs)]
        if not self.args.clean_frames:
            cmd.append('--resume')
        sh(cmd, log=self.p('render.log'), env=self.env)
        lines = open(self.p('render.log'), encoding='utf8').read().strip().splitlines()
        if lines:
            print('  ', lines[-1], flush=True)

    def post(self):
        sh([sys.executable, str(BLOX / 'post.py'), self.d], log=self.p('post.log'), env=self.env)
        print('   ->', self.p('out', self.name + '.mp4'), flush=True)

    def verify(self):
        w, h = (1920, 1080) if self.args.aspect == '16:9' else (1080, 1920)
        w = int(round(w * self.args.res_percent / 100.0))
        h = int(round(h * self.args.res_percent / 100.0))
        sh([sys.executable, str(SCRIPTS / 'verify.py'), self.d,
            '--width', str(w), '--height', str(h), '--fps', str(FPS),
            '--contact-sheet', self.p('CONTACT_SHEET.jpg'),
            '--json-out', self.p('verify.json')], env=self.env)


def main():
    ap = argparse.ArgumentParser(description='Antigravity global roblox-animation runner')
    ap.add_argument('project_dir', help='Path to project folder containing shots.py')
    ap.add_argument('stages', nargs='*', help='Stages: shots voice compile stills render post verify (or all)')
    ap.add_argument('--aspect', default='9:16', choices=['9:16', '16:9'])
    ap.add_argument('--captions', action='store_true', help='Enable burned-in word captions (OFF by default)')
    ap.add_argument('--branding', action='store_true', help='Enable upstream Beta Version branding & end card (OFF by default)')
    ap.add_argument('--clean-frames', action='store_true', help='Wipe frames/ before render (disables checkpoint/resume)')
    ap.add_argument('--procs', type=int, default=0, help='Blender render worker count (0 = safe auto from RAM)')
    ap.add_argument('--post-workers', type=int, default=2, help='Bounded post-compositing workers')
    ap.add_argument('--res-percent', type=int, default=100, help='Render resolution percentage (50 for fast preview)')
    ap.add_argument('--samples', type=int, default=20, help='EEVEE TAA render samples')
    ap.add_argument('--voice-backend', default='kokoro', choices=['kokoro', 'custom', 'external'])
    ap.add_argument('--voice-device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    ap.add_argument('--external-voice-cmd', help='External TTS hook command template when --voice-backend external')
    ap.add_argument('--no-tighten', action='store_true', help='Use upstream 0.08/0.25s voice padding')
    ap.add_argument('--no-voice', action='store_true', help='Skip voice synthesis')
    args = ap.parse_args()

    stages = args.stages or ['shots', 'voice', 'compile', 'stills']
    if stages == ['all']:
        stages = ['shots', 'voice', 'compile', 'stills', 'render', 'post', 'verify']

    runner = Runner(args.project_dir, args)
    t0 = time.time()
    print(f'[roblox-animation] project={runner.d} aspect={args.aspect} procs={runner.procs} '
          f'captions={args.captions} branding={args.branding} resume={not args.clean_frames}', flush=True)
    for st in stages:
        if not hasattr(runner, st):
            sys.exit(f'Unknown stage: {st}')
        print(f'== {st}', flush=True)
        getattr(runner, st)()
    print(f'== done in {time.time() - t0:.1f} s', flush=True)


if __name__ == '__main__':
    main()
