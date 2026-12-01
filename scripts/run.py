#!/usr/bin/env python3
"""Canonical Unified Skill Runner for `roblox-animation` (Antigravity + Codex SSOT).

Shared production defaults across BOTH adapters:
  - 9:16 (1080x1920) vertical or --aspect 16:9 (1920x1080)
  - Clean output: captions OFF, branding OFF by default (opt-in via --captions/--branding
    or BLOX_CAPTIONS=1 / BLOX_BRANDING=1)
  - Strict Blender --python-exit-code 1 on compile and render workers
  - Immutable render manifest validation (`render_manifest.json`) preventing stale frame reuse
  - Checkpoint & resume ON by default (--clean-frames to wipe, --isolate-stale to quarantine mismatch)
  - Accurate cross-platform RAM detection, bounded concurrency, and HF_HUB_DISABLE_XET=1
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
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import doctor
import engine_info
import run_manifest
import runtime_paths

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
FPS = 30


def _env_flag(name, default=False):
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ('1', 'true', 'yes', 'on')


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
    def __init__(self, proj_dir, args, require_blender=True):
        self.d = os.path.abspath(proj_dir)
        self.name = os.path.basename(self.d.rstrip('/\\'))
        self.args = args
        self.blender = doctor.detect_blender()
        if require_blender and not self.blender:
            sys.exit('Blender not found: install Blender 5.x or set BLENDER env var')
        total_gb, avail_gb = doctor.memory_info_gb()
        auto_procs = doctor.recommended_procs(avail_gb, total_gb)
        env_procs = int(os.environ['BLOX_PROCS']) if os.environ.get('BLOX_PROCS', '').isdigit() else 0
        req_procs = args.procs if args.procs else (env_procs if env_procs else auto_procs)
        self.procs = max(1, min(3, req_procs))
        env_post = os.environ.get('BLOX_POST_WORKERS') or os.environ.get('BLOX_POST_PROCS')
        post_req = args.post_workers if args.post_workers is not None else (int(env_post) if env_post and env_post.isdigit() else 2)
        self.post_workers = max(1, min(os.cpu_count() or 2, post_req))
        self.res_percent = args.res_percent if args.res_percent is not None else int(os.environ.get('BLOX_RES_PERCENT', '100'))
        self.samples = args.samples if args.samples is not None else int(os.environ.get('BLOX_SAMPLES', '20'))
        # Precedence: CLI (--captions / --no-captions) > BLOX_CAPTIONS env > project timed.json spec['captions'] (default False!)
        spec_captions = False
        spec_cap_style = None
        tp = os.path.join(self.d, 'timed.json')
        if os.path.isfile(tp):
            try:
                _sp0 = json.load(open(tp, encoding='utf8'))
                spec_captions = bool(_sp0.get('captions', False))
                spec_cap_style = _sp0.get('caption_style')
            except Exception:
                pass
        if args.captions:
            self._captions_override = True
            self.captions = True
        elif args.no_captions:
            self._captions_override = False
            self.captions = False
        elif os.environ.get('BLOX_CAPTIONS') not in (None, ''):
            self._captions_override = _env_flag('BLOX_CAPTIONS', False)
            self.captions = self._captions_override
        else:
            self._captions_override = None
            self.captions = spec_captions
        self.caption_style = args.caption_style or os.environ.get('BLOX_CAPTION_STYLE') or spec_cap_style or 'legacy'
        self.branding = True if args.branding else (False if args.no_branding else _env_flag('BLOX_BRANDING', False))
        self.no_voice = args.no_voice or _env_flag('BLOX_NO_VOICE', False)
        self.offline = bool(getattr(args, 'offline', False))
        self.allow_music_download = bool(getattr(args, 'allow_music_download', False)) and not self.offline
        self.require_external_music = bool(getattr(args, 'require_external_music', False))
        self.music_id = getattr(args, 'music_id', None)
        self.no_music = bool(getattr(args, 'no_music', False))
        self.meme_policy_cli = getattr(args, 'meme_policy', None)
        self.legacy_render = bool(getattr(args, 'legacy_render', False)) or _env_flag('BLOX_LEGACY_RENDER', False)
        self.runtime_root = str(runtime_paths.resolve_runtime_root(getattr(args, 'runtime_root', None)))
        self.env = os.environ.copy()
        self.env['BLOX_RUNTIME_ROOT'] = self.runtime_root
        self.env.setdefault('HF_HOME', str(runtime_paths.resolve_hf_home(self.runtime_root)))
        if self.blender:
            self.env['BLENDER'] = self.blender
        self.env['HF_HUB_DISABLE_XET'] = '1'
        self.env['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
        self.env['BLOX_ASPECT'] = args.aspect
        self.env['BLOX_RES_PERCENT'] = str(self.res_percent)
        self.env['BLOX_SAMPLES'] = str(self.samples)
        if self._captions_override is not None:
            self.env['BLOX_CAPTIONS'] = '1' if self._captions_override else '0'
        else:
            self.env.pop('BLOX_CAPTIONS', None)
        if args.caption_style:
            self.env['BLOX_CAPTION_STYLE'] = args.caption_style
        self.env['BLOX_BRANDING'] = '1' if self.branding else '0'
        self.env['BLOX_POST_WORKERS'] = str(self.post_workers)
        self.env['BLOX_POST_PROCS'] = str(self.post_workers)
        if getattr(args, 'encoder', None):
            self.env['BLOX_ENCODER'] = str(args.encoder)
        if getattr(args, 'incremental', False):
            self.env['BLOX_INCREMENTAL'] = '1'
        if getattr(args, 'cache_dir', None):
            self.env['BLOX_RENDER_CACHE_DIR'] = str(args.cache_dir)
        if getattr(args, 'no_adaptive_chunks', False):
            self.env['BLOX_ADAPTIVE_CHUNKS'] = '0'
        elif getattr(args, 'adaptive_render', False):
            self.env['BLOX_ADAPTIVE_CHUNKS'] = '1'
        self.env.setdefault('OMP_NUM_THREADS', '4')
        self.env.setdefault('OPENBLAS_NUM_THREADS', '4')

    def effective_config(self):
        return {
            'project': self.d,
            'aspect': self.args.aspect,
            'res_percent': self.res_percent,
            'samples': self.samples,
            'procs': self.procs,
            'post_workers': self.post_workers,
            'captions': self.captions,
            'caption_style': self.caption_style if self.captions else None,
            'branding': self.branding,
            'no_voice': self.no_voice,
            'resume': not self.args.clean_frames,
            'isolate_stale': self.args.isolate_stale,
            'incremental': bool(getattr(self.args, 'incremental', False) or self.env.get('BLOX_INCREMENTAL') == '1'),
            'adaptive_chunks': not bool(getattr(self.args, 'no_adaptive_chunks', False) or self.env.get('BLOX_ADAPTIVE_CHUNKS') == '0'),
            'encoder': getattr(self.args, 'encoder', None) or self.env.get('BLOX_ENCODER', 'auto'),
            'voice_backend': self.args.voice_backend,
            'offline': self.offline,
            'allow_music_download': self.allow_music_download,
            'require_external_music': self.require_external_music,
            'music_id': self.music_id,
            'no_music': self.no_music,
            'meme_policy': self.meme_policy_cli,
            'runtime_root': self.runtime_root,
        }

    def p(self, *parts):
        return os.path.join(self.d, *parts)

    def spec(self):
        return json.load(open(self.p('timed.json'), encoding='utf8'))

    def cuts(self):
        sp = self.spec()
        return [round(x['t0'] * FPS) for x in sp['shots']] + [math.ceil(sp['dur'] * FPS)]

    def shots(self):
        sh([sys.executable, self.p('shots.py')], cwd=self.d, env=self.env)
        if self._captions_override is None and os.path.isfile(self.p('timed.json')):
            try:
                _sp1 = json.load(open(self.p('timed.json'), encoding='utf8'))
                self.captions = bool(_sp1.get('captions', False))
                if _sp1.get('caption_style'):
                    self.caption_style = str(_sp1['caption_style'])
            except Exception:
                pass
        own = os.path.exists(self.p('vo.wav')) and os.path.exists(self.p('words.json')) and not os.path.exists(self.p('.voice_kokoro'))
        if not own:
            json.dump(placeholder_words(self.spec()), open(self.p('words.json'), 'w', encoding='utf8'))
            print('   words.json: placeholder timings (replaced by voice stage)', flush=True)

    def voice(self):
        if self.no_voice:
            print('   --no-voice / BLOX_NO_VOICE=1: skipping TTS', flush=True)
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

    def audio_preflight(self):
        """Shared AUDIO_PREFLIGHT checkpoint before compile: resolves music/SFX/promoted memes,
        acquires authorized music only if allowed, caches beatmaps, freezes AUDIO_PLAN.json,
        and compiles beat-aware EDIT_TIMELINE.json / EDIT_MARKERS.csv / BEAT_ALIGNMENT_REPORT.csv."""
        import sound_director
        import story_director
        sp = self.spec()
        pol_ovr = {}
        if self.no_music:
            pol_ovr['mode'] = 'none'
            pol_ovr['require_external_music'] = False
        elif self.music_id:
            pol_ovr['mode'] = 'explicit'
            pol_ovr['preferred_track_id'] = self.music_id
        if self.require_external_music and not self.no_music:
            pol_ovr['require_external_music'] = True
            pol_ovr['fallback'] = 'error'
        if self.offline:
            pol_ovr['allow_network'] = False
        elif self.allow_music_download:
            pol_ovr['allow_network'] = True
        meme_ovr = {'mode': self.meme_policy_cli} if self.meme_policy_cli else None
        rt = Path(self.runtime_root) if self.runtime_root else None
        plan = sound_director.prepare_audio_plan(
            self.d, spec=sp, policy=pol_ovr or None, meme_policy=meme_ovr,
            runtime_root_override=rt, allow_network=(False if self.offline else (True if self.allow_music_download else None)),
        )
        story_director.compile_edit_timeline(sp, out_dir=Path(self.d), audio_plan=plan)
        segs = plan.get('music_segments') or []
        used_ids = [s.get('used_track_id') for s in segs]
        print(
            f"   AUDIO_PREFLIGHT frozen: plan={plan['plan_sha256'][:12]} mode={plan['music_policy']['mode']} "
            f"tracks={used_ids} cues={len(plan.get('sfx_cues') or [])} beats={len(plan.get('timeline_beats_s') or [])}",
            flush=True,
        )
        return plan

    def _needs_audio_preflight(self):
        if getattr(self.args, 'audio_preflight', False) or self.no_music or self.music_id or self.require_external_music or self.meme_policy_cli:
            return True
        if not os.path.isfile(self.p('timed.json')):
            return False
        sp = self.spec()
        return bool(
            sp.get('music_policy')
            or sp.get('music_tracks')
            or sp.get('meme_policy')
            or sp.get('world_rules')
            or sp.get('use_sound_director')
            or sp.get('audio_cues')
        )

    def _needs_world_preflight(self):
        if not os.path.isfile(self.p('timed.json')):
            return False
        return bool(self.spec().get('world'))

    def world_preflight(self):
        """Internal R3 WORLD_PREFLIGHT stage before compile: validates spec['world'], generates MIT terrain,
        computes walkable surfaces, and freezes immutable WORLD_PLAN.json & WORLD_ASSET_MANIFEST.json."""
        import world_preflight as _wp
        res = _wp.run_world_preflight(Path(self.d), spec=self.spec(), export_terrain_bundle=True)
        if res.get('enabled'):
            print(
                f"   WORLD_PREFLIGHT frozen: world={res['world_id']} layout={res['layout']} "
                f"plan={res['world_plan_sha256'][:12]} terrain={res['terrain_hash'][:12]} "
                f"walkables={res['walkable_surfaces_count']}",
                flush=True,
            )
        return res

    def environment_qa(self):
        """Automated R3.R1 strict technical & visual truth world QA critic (never fabricates human creative sign-off)."""
        cmd = [
            sys.executable, str(SCRIPTS / 'environment_qa.py'), self.d,
            '--json-out', self.p('environment_qa.json'),
            '--sheet-out', self.p('WORLD_QA_SHEET.jpg'),
        ]
        qa_mode = getattr(self.args, 'qa_mode', None)
        if qa_mode:
            cmd += ['--mode', qa_mode]
        sh(cmd, env=self.env)

    def compile(self):
        if not self.blender:
            sys.exit('Blender not found: install Blender 5.x or set BLENDER env var')
        # HF1.ASYNC 10.1: Overlap independent AUDIO_PREFLIGHT and WORLD_PREFLIGHT safely in parallel!
        need_a = self._needs_audio_preflight()
        need_w = self._needs_world_preflight()
        if need_a and need_w:
            from concurrent.futures import ThreadPoolExecutor
            t_pf = time.time()
            with ThreadPoolExecutor(max_workers=2) as pool:
                fa = pool.submit(self.audio_preflight)
                fw = pool.submit(self.world_preflight)
                fa.result()
                fw.result()
            print(f'   [async preflight] AUDIO_PREFLIGHT || WORLD_PREFLIGHT completed in {time.time() - t_pf:.2f}s', flush=True)
        else:
            if need_a:
                self.audio_preflight()
            if need_w:
                self.world_preflight()
        # Stage compile.log atomically and verify fresh scene.blend + clash.txt + clean anims
        log_tmp = self.p(f'.compile.tmp.{os.getpid()}.log')
        sh([self.blender, '-b', '--factory-startup', '--python-exit-code', '1',
            '-P', str(BLOX / 'compile.py'), '--', self.d],
           log=log_tmp, env=self.env)
        runtime_paths.atomic_replace(Path(log_tmp), Path(self.p('compile.log')))
        if not os.path.isfile(self.p('scene.blend')) or not os.path.isfile(self.p('clash.txt')):
            sys.exit('Compile did not produce scene.blend and clash.txt')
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

    def render(self, overlap_audio_mix=False):
        if self.args.clean_frames and os.path.isdir(self.p('frames')):
            shutil.rmtree(self.p('frames'))
        cmd = [sys.executable, str(BLOX / 'render_par.py'), self.d, str(self.procs)]
        if not self.args.clean_frames:
            cmd.append('--resume')
        if self.args.isolate_stale:
            cmd.append('--isolate-stale')
        if self.legacy_render:
            cmd.append('--legacy-render')
        if getattr(self.args, 'incremental', False):
            cmd.append('--incremental')
        if getattr(self.args, 'cache_dir', None):
            cmd += ['--cache-dir', str(self.args.cache_dir)]
        if getattr(self.args, 'no_adaptive_chunks', False):
            cmd.append('--no-adaptive-chunks')
        if getattr(self.args, 'frame_timeout', None):
            cmd += ['--frame-timeout', str(self.args.frame_timeout)]

        # HF1.ASYNC 10.1 + 10.5 + R3.R2.A2/A9: Safely overlap `post.py --mix-only` alongside Blender render!
        can_overlap = (
            overlap_audio_mix
            and not self.legacy_render
            and os.path.isfile(self.p('timed.json'))
            and (not self._needs_audio_preflight() or os.path.isfile(self.p('AUDIO_PLAN.json')))
        )
        if can_overlap:
            import asyncio as _aio
            import task_scheduler as _ts
            est_render_ram = round(min(8.0, max(2.4, 2.4 * int(self.procs))), 2)
            ok_adm, _msg, _snap = _ts.check_resource_admission(
                [Path(self.d)], estimated_disk_gib=0.35, require_ram_gib=est_render_ram, strict_ram_reserve=True,
            )
            if ok_adm:
                print('   [async pipeline] overlapping render_par || post --mix-only via BoundedDAGScheduler', flush=True)
                sched = _ts.BoundedDAGScheduler(Path(self.d), max_blender=1, max_cpu_python=1)
                sp_r = self.spec()
                est_frames = max(1, int(math.ceil(float(sp_r.get('dur', 30.0)) * int(sp_r.get('fps', 30)))))
                default_job_timeout = max(7200.0, min(43200.0, est_frames * 25.0))
                # R3.R2.A9 FIX: Separate total job deadline (BLOX_RENDER_JOB_TIMEOUT) from per-chunk timeout (BLOX_WORKER_TIMEOUT)!
                render_job_timeout = float(os.environ.get('BLOX_RENDER_JOB_TIMEOUT') or default_job_timeout)
                tasks = [
                    _ts.TaskSpec(
                        id='render_frames', cmd=cmd, resource_class='blender_gpu',
                        env=self.env, timeout_s=render_job_timeout,
                        estimated_ram_gib=est_render_ram, log_path=self.p('render.log'),
                    ),
                    _ts.TaskSpec(
                        id='premix_audio',
                        cmd=[sys.executable, str(BLOX / 'post.py'), self.d, '--mix-only'],
                        resource_class='cpu_python', env=self.env, timeout_s=600.0,
                        estimated_ram_gib=0.6, expected_outputs=[self.p('mix.wav')],
                        log_path=self.p('premix.log'), allow_fail=True,
                    ),
                ]
                ledger = _aio.run(sched.run_dag(tasks))
                r_task = next((x for x in ledger['tasks'] if x['id'] == 'render_frames'), None)
                if not r_task or r_task['status'] != 'PASS':
                    tail = open(self.p('render.log'), encoding='utf8', errors='replace').read()[-900:] if os.path.isfile(self.p('render.log')) else ''
                    sys.exit(f"Stage render failed in async DAG ({r_task}):\n{tail}")
                lines = open(self.p('render.log'), encoding='utf8').read().strip().splitlines()
                if lines:
                    print('  ', lines[-1], flush=True)
                return

        sh(cmd, log=self.p('render.log'), env=self.env)
        lines = open(self.p('render.log'), encoding='utf8').read().strip().splitlines()
        if lines:
            print('  ', lines[-1], flush=True)

    def post(self):
        # Reject missing or stale frozen AUDIO_PLAN.json on modern audio-preflight projects rather than silently regenerating a different timeline
        if self._needs_audio_preflight():
            plan_p = Path(self.p('AUDIO_PLAN.json'))
            if not plan_p.is_file():
                sys.exit('Missing frozen AUDIO_PLAN.json for modern audio project; run audio_preflight/compile before post')
            try:
                plan = json.loads(plan_p.read_text(encoding='utf8'))
                sp = self.spec()
                if abs(float(plan.get('dur', -1.0)) - float(sp.get('dur', 0.0))) > 0.05:
                    sys.exit(f'Stale AUDIO_PLAN.json duration ({plan.get("dur")}s) != timed.json ({sp.get("dur")}s); re-run audio_preflight')
                plan_body = {k: v for k, v in plan.items() if k != 'plan_sha256'}
                import hashlib as _hl
                calc_sha = _hl.sha256(json.dumps(plan_body, sort_keys=True).encode('utf8')).hexdigest()
                if plan.get('plan_sha256') and calc_sha != plan['plan_sha256']:
                    sys.exit('Tampered/corrupt AUDIO_PLAN.json (plan_sha256 mismatch); re-run audio_preflight')
            except SystemExit:
                raise
            except Exception as exc:
                sys.exit(f'Invalid AUDIO_PLAN.json: {exc}')
        sh([sys.executable, str(BLOX / 'post.py'), self.d], log=self.p('post.log'), env=self.env)
        print('   ->', self.p('out', self.name + '.mp4'), flush=True)

    def verify(self):
        w, h = (1920, 1080) if self.args.aspect == '16:9' else (1080, 1920)
        w = int(round(w * self.res_percent / 100.0))
        h = int(round(h * self.res_percent / 100.0))
        cmd = [sys.executable, str(SCRIPTS / 'verify.py'), self.d,
               '--width', str(w), '--height', str(h), '--fps', str(FPS),
               '--contact-sheet', self.p('CONTACT_SHEET.jpg'),
               '--json-out', self.p('verify.json')]
        cmd.append('--branding' if self.branding else '--no-branding')
        if self.no_voice:
            cmd.append('--no-voice')
        sh(cmd, env=self.env)
        if os.path.isfile(self.p('WORLD_BUILD_REPORT.json')):
            self.environment_qa()


def build_parser():
    ap = argparse.ArgumentParser(description='Unified roblox-animation runner (Antigravity + Codex)')
    ap.add_argument('project_dir', help='Path to project folder containing shots.py')
    ap.add_argument('stages', nargs='*', help='Stages: shots voice compile stills render post verify (or all)')
    ap.add_argument('--aspect', default=os.environ.get('BLOX_ASPECT', '9:16'), choices=['9:16', '16:9'])
    ap.add_argument('--captions', action='store_true', help='Enable burned-in word captions (OFF by default)')
    ap.add_argument('--no-captions', action='store_true', help='Force captions OFF even if BLOX_CAPTIONS=1 or timed.json sets captions=True')
    ap.add_argument('--caption-style', default=None, choices=['legacy', 'rbx_dynamic_story'], help='Optional caption style override')
    ap.add_argument('--branding', action='store_true', help='Enable Beta Version branding & end card (OFF by default)')
    ap.add_argument('--no-branding', action='store_true', help='Force branding OFF even if BLOX_BRANDING=1')
    ap.add_argument('--clean-frames', action='store_true', help='Wipe frames/ before render (disables checkpoint/resume)')
    ap.add_argument('--isolate-stale', action='store_true', help='Quarantine mismatched stale frames instead of aborting on resume')
    ap.add_argument('--legacy-render', action='store_true', help='Use legacy per-chunk cold-spawn Blender batch renderer instead of persistent workers')
    ap.add_argument('--adaptive-render', action='store_true', help='Explicitly enable adaptive cost-aware persistent chunk scheduling (default ON in persistent mode)')
    ap.add_argument('--no-adaptive-chunks', action='store_true', help='Disable per-shot cost-aware chunk sizing (use fixed dynamic chunk + tail taper)')
    ap.add_argument('--incremental', action='store_true', help='Enable verified shot-level content-addressed render cache & selective invalidation')
    ap.add_argument('--cache-dir', default=None, help='Optional override directory for immutable shot-level render cache')
    ap.add_argument('--frame-timeout', type=float, default=None, help='Per-frame worker inactivity watchdog timeout in seconds')
    ap.add_argument('--encoder', default=None, choices=['auto', 'libx264', 'h264_nvenc', 'h264_qsv', 'h264_mf', 'h264_videotoolbox'], help='Video encoder selection (default: auto -> libx264/nvenc)')
    ap.add_argument('--procs', type=int, default=0, help='Blender render worker count (0 = BLOX_PROCS or safe auto from RAM)')
    ap.add_argument('--post-workers', type=int, default=None, help='Bounded post-compositing workers')
    ap.add_argument('--res-percent', type=int, default=None, help='Render resolution percentage (50 for fast preview)')
    ap.add_argument('--samples', type=int, default=None, help='EEVEE TAA render samples')
    ap.add_argument('--voice-backend', default='kokoro', choices=['kokoro', 'custom', 'external'])
    ap.add_argument('--voice-device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    ap.add_argument('--external-voice-cmd', help='External TTS hook command template when --voice-backend external')
    ap.add_argument('--no-tighten', action='store_true', help='Use upstream 0.08/0.25s voice padding')
    ap.add_argument('--no-voice', action='store_true', help='Skip voice synthesis')
    ap.add_argument('--audio-preflight', action='store_true', help='Run shared AUDIO_PREFLIGHT before compile/post')
    ap.add_argument('--allow-music-download', action='store_true', help='Permit authorized external NCS download during preflight')
    ap.add_argument('--offline', action='store_true', help='Forbid all network access during audio preflight')
    ap.add_argument('--require-external-music', action='store_true', help='Fail closed if verified external music is unavailable (no silent procedural fallback)')
    ap.add_argument('--music-id', default=None, help='Explicit music track_id override')
    ap.add_argument('--no-music', action='store_true', help='Disable background music cleanly (zero MUSIC_STEM, keep voice/SFX)')
    ap.add_argument('--meme-policy', default=None, choices=['auto', 'off'], help='Promoted user meme SFX selection policy')
    ap.add_argument('--audio-audit', action='store_true', help='Print shared runtime music/SFX/meme inventory audit and exit')
    ap.add_argument('--runtime-root', default=None, help='Override shared BLOX_RUNTIME_ROOT directory')
    ap.add_argument('--qa-mode', choices=['preview', 'draft', 'release'], default=None, help='Strictness mode for environment_qa')
    ap.add_argument('--print-effective-config', action='store_true', help='Print resolved runner/engine JSON and exit')
    return ap


def main(argv=None, invoked_file=None):
    ap = build_parser()
    args = ap.parse_intermixed_args(argv)

    if args.audio_audit:
        import music_registry, sfx_registry, sfx_meme_pack
        rt = Path(args.runtime_root) if args.runtime_root else None
        m_inv = music_registry.load_local_music_inventory(rt) or music_registry.audit_music_library(allow_network=False, runtime_root_override=rt, analyze_beats=False)
        s_inv = sfx_registry.load_local_sfx_inventory(rt)
        u_inv = sfx_meme_pack.load_user_meme_inventory(rt)
        print(json.dumps({
            'runtime_root': str(music_registry.runtime_root(rt)),
            'music': (m_inv or {}).get('summary'),
            'sfx': (s_inv or {}).get('summary'),
            'user_meme_pack': (u_inv or {}).get('summary'),
        }, indent=2))
        return

    stages = args.stages or ['shots', 'voice', 'compile', 'stills']
    if stages == ['all']:
        stages = ['shots', 'voice', 'compile', 'stills', 'render', 'post', 'verify']
    if args.audio_preflight and 'audio_preflight' not in stages and 'compile' not in stages:
        stages = ['audio_preflight'] + stages

    eng = engine_info.collect_engine_info(invoked_file=invoked_file or __file__, runtime_root_override=args.runtime_root)
    needs_bl = (not args.print_effective_config) and any(st in ('compile', 'stills', 'render') for st in stages)
    runner = Runner(args.project_dir, args, require_blender=needs_bl)
    if args.print_effective_config:
        print(json.dumps({'engine': eng, 'config': runner.effective_config(), 'stages': stages}, indent=2))
        return

    t0 = time.time()
    print(
        f"[roblox-animation] adapter={eng['agent_adapter']} commit={str(eng['git_commit'])[:12]} "
        f"sha256={eng['engine_sha256'][:16]} project={runner.d} aspect={args.aspect} "
        f"res={runner.res_percent}% procs={runner.procs} captions={runner.captions} "
        f"branding={runner.branding} resume={not args.clean_frames}",
        flush=True,
    )
    for st in stages:
        if not hasattr(runner, st):
            sys.exit(f'Unknown stage: {st}')
        print(f'== {st}', flush=True)
        if st == 'render' and 'post' in stages:
            runner.render(overlap_audio_mix=True)
        else:
            getattr(runner, st)()
    print(f'== done in {time.time() - t0:.1f} s', flush=True)


if __name__ == '__main__':
    main()
