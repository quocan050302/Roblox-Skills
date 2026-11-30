#!/usr/bin/env python3
"""R2.A4.R2 Mandatory Windows-Native & Cross-Platform Runtime, Skill Installer,
Security, Rights-Hardening, and Adapter-Parity Tests."""
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / 'scripts'
KIT = REPO_ROOT / 'kit'
for p in (str(SCRIPTS), str(KIT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import bootstrap_runtime
import engine_info
import install_skill
import music_registry
import runtime_paths
import sfx_meme_pack
import sfx_registry
import sound_director


FFMPEG = shutil.which('ffmpeg') or 'ffmpeg'


def _make_mp3(path: Path, freq_hz: float = 510.0, dur_s: float = 0.5, sr: int = 48000):
    wav_tmp = path.with_suffix('.tmp.wav')
    t = np.arange(int(sr * dur_s)) / float(sr)
    sig = (0.35 * np.sin(2.0 * np.pi * freq_hz * t) * np.exp(-2.0 * t)).astype(np.float32)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    wavfile.write(str(wav_tmp), sr, np.stack([pcm, pcm], axis=1))
    subprocess.run(
        [FFMPEG, '-v', 'error', '-y', '-i', str(wav_tmp), '-c:a', 'libmp3lame', '-b:a', '128k', str(path)],
        check=True,
    )
    wav_tmp.unlink(missing_ok=True)


def _build_meme_zip(zip_path: Path, entries: list):
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(['file', 'ten_am_thanh', 'url_nguon', 'thoi_luong_giay', 'nhom', 'ngay_tai', 'muc_tim_thay', 'giay_phep', 'sha256'])
        for e in entries:
            w.writerow([
                e['rel'], e['title'], e.get('source_url', 'https://example.invalid/orig'),
                '0.5', e['category'], '2026-11-30', e.get('tags', 'comedy'),
                'unverified', e['sha256'],
            ])
        zf.writestr('SOURCES.csv', buf.getvalue())
        zf.writestr('README.txt', 'Synthetic original fixture\n')
        for e in entries:
            zf.writestr(e['rel'], e['data'])


class R2A4R2WindowsRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='test_r2_a4_r2_'))

    def tearDown(self):
        # Safely unlink any junctions before rmtree
        for p in sorted(self.tmp.rglob('*'), key=lambda x: len(x.parts), reverse=True):
            try:
                if runtime_paths.is_reparse_point(p):
                    runtime_paths.remove_link_only(p)
            except OSError:
                pass
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_runtime_root_precedence_and_foreign_os_config_guard(self):
        cli_rt = self.tmp / 'cli_rt'
        env_rt = self.tmp / 'env_rt'
        cfg_rt = self.tmp / 'cfg_rt'

        old_env = os.environ.get('BLOX_RUNTIME_ROOT')
        try:
            os.environ['BLOX_RUNTIME_ROOT'] = str(env_rt)
            self.assertEqual(runtime_paths.resolve_runtime_root(cli_rt, host_cfg={'runtime_root': str(cfg_rt)}), cli_rt.resolve())
            self.assertEqual(runtime_paths.resolve_runtime_root(None, host_cfg={'runtime_root': str(cfg_rt)}), env_rt.resolve())
            os.environ.pop('BLOX_RUNTIME_ROOT', None)
            self.assertEqual(runtime_paths.resolve_runtime_root(None, host_cfg={'runtime_root': str(cfg_rt)}), cfg_rt.resolve())
            # Foreign OS path in config must be ignored safely
            foreign = '/Users/macbook/.local/share/roblox-animation-runtime' if runtime_paths.IS_WINDOWS else r'C:\Users\demo\AppData\Local\roblox-animation-runtime'
            self.assertEqual(
                runtime_paths.resolve_runtime_root(None, host_cfg={'runtime_root': foreign}),
                runtime_paths.platform_default_runtime_root(),
            )
        finally:
            if old_env is None:
                os.environ.pop('BLOX_RUNTIME_ROOT', None)
            else:
                os.environ['BLOX_RUNTIME_ROOT'] = old_env

    def test_paths_with_spaces_unicode_reserved_names_and_junction_escape(self):
        uni_root = self.tmp / 'workspace café 世界 01'
        uni_root.mkdir(parents=True, exist_ok=True)
        inside = uni_root / 'sub dir' / 'clip_ü.wav'
        inside.parent.mkdir(parents=True, exist_ok=True)
        inside.write_bytes(b'RIFFTEST')
        self.assertEqual(runtime_paths.ensure_within(inside, uni_root), inside.resolve())

        # Reserved Windows names & trailing dots/spaces rejected
        for bad in ('CON.mp3', 'sub/NUL.wav', 'COM1', 'dir/file ', 'dir/file..', '../escape.mp3', r'C:\Windows\win.ini'):
            with self.assertRaises(ValueError, msg=bad):
                runtime_paths.validate_relative_segment(bad, reject_reserved_windows=True)

        # Junction / symlink escape outside root MUST be rejected
        outside = self.tmp / 'outside_secret'
        outside.mkdir(parents=True, exist_ok=True)
        secret_f = outside / 'secret.txt'
        secret_f.write_text('secret', encoding='utf8')
        link_p = uni_root / 'escape_link'
        runtime_paths.create_directory_junction(link_p, outside)
        with self.assertRaises(PermissionError):
            runtime_paths.ensure_within(link_p / 'secret.txt', uni_root)
        runtime_paths.remove_link_only(link_p)
        self.assertTrue(secret_f.is_file(), 'Removing junction must never delete target files')

    def test_zip_safety_rejects_casefold_collision_and_reserved_windows_names(self):
        z_cf = self.tmp / 'casefold.zip'
        with zipfile.ZipFile(z_cf, 'w') as zf:
            zf.writestr('impacts_reveals/Pop.mp3', b'1234')
            zf.writestr('impacts_reveals/pop.mp3', b'5678')
        with self.assertRaises(ValueError):
            sfx_meme_pack.inspect_zip_safety(z_cf)
        with self.assertRaises(ValueError):
            sfx_registry.safe_extract_zip(z_cf, self.tmp / 'out_cf')

        z_res = self.tmp / 'reserved.zip'
        with zipfile.ZipFile(z_res, 'w') as zf:
            zf.writestr('voice_reactions/NUL.mp3', b'1234')
        with self.assertRaises(ValueError):
            sfx_meme_pack.inspect_zip_safety(z_res)
        with self.assertRaises(ValueError):
            sfx_registry.safe_extract_zip(z_res, self.tmp / 'out_res')

    def test_cross_platform_exclusive_file_lock_contention(self):
        lp = self.tmp / 'locks' / 'shared.lock'
        events = []

        def holder():
            with runtime_paths.file_lock(lp, timeout_s=5.0):
                events.append(('acquire_1', time.monotonic()))
                time.sleep(0.35)
                events.append(('release_1', time.monotonic()))

        t = threading.Thread(target=holder)
        t.start()
        time.sleep(0.08)
        with runtime_paths.file_lock(lp, timeout_s=5.0):
            events.append(('acquire_2', time.monotonic()))
        t.join(timeout=5.0)
        names = [e[0] for e in events]
        self.assertEqual(names, ['acquire_1', 'release_1', 'acquire_2'])

    def test_canonical_engine_fingerprint_normalizes_crlf_vs_lf(self):
        fake_repo = self.tmp / 'repo_fp'
        (fake_repo / 'scripts').mkdir(parents=True)
        (fake_repo / 'kit').mkdir(parents=True)
        (fake_repo / 'scripts' / 'a.py').write_bytes(b'print("hello")\nvalue = 1\n')
        (fake_repo / 'kit' / 'b.json').write_bytes(b'{"k": 1}\n')
        h_lf, _ = engine_info.compute_engine_fingerprint(fake_repo)
        (fake_repo / 'scripts' / 'a.py').write_bytes(b'print("hello")\r\nvalue = 1\r\n')
        (fake_repo / 'kit' / 'b.json').write_bytes(b'{"k": 1}\r\n')
        h_crlf, _ = engine_info.compute_engine_fingerprint(fake_repo)
        self.assertEqual(h_lf, h_crlf, 'CRLF and LF checkouts must share identical engine_sha256')

    def test_meme_rights_hardening_policy_off_exclusion_trivial_evidence_and_tamper(self):
        rt = self.tmp / 'rt_meme'
        p1 = self.tmp / 'orig_boing.mp3'
        _make_mp3(p1, freq_hz=540.0, dur_s=0.45)
        b1 = p1.read_bytes()
        zp = self.tmp / 'orig.zip'
        _build_meme_zip(zp, [{
            'category': 'impacts_reveals',
            'rel': 'impacts_reveals/001_orig_boing.mp3',
            'title': 'Orig Boing',
            'data': b1,
            'sha256': hashlib.sha256(b1).hexdigest(),
        }])
        inv = sfx_meme_pack.import_user_meme_pack(str(zp), runtime_root_override=rt)
        aid = inv['records'][0]['id']

        # 1. Trivial / non-credible evidence strings MUST be rejected!
        for bad_ev in ('', 'ok', 'local', 'free', 'a' * 20):
            with self.assertRaises(PermissionError, msg=f'Should reject trivial evidence {bad_ev!r}'):
                sfx_meme_pack.promote_meme_asset(aid, {'license': 'CC0-1.0', 'evidence_source': bad_ev}, runtime_root_override=rt)

        # 2. Valid asset-specific evidence promotes cleanly
        ev = {
            'license': 'CC0-1.0',
            'evidence_source': 'Synthetic original CC0 test waveform authored locally in R2.A4.R2 unit test',
            'allowed_contexts': ['monetized_ugc'],
            'authorized_by': 'unit_test_suite',
        }
        rec = sfx_meme_pack.promote_meme_asset(aid, ev, runtime_root_override=rt)
        self.assertTrue(rec['promoted_to_production'])

        # 3. meme_policy=off MUST block explicit USER-MEME-* (cannot silently force auto!)
        proj = self.tmp / 'proj_off'
        proj.mkdir()
        spec_off = {
            'dur': 2.0,
            'shots': [{'t0': 0.0, 't1': 2.0, 'text': 'Hi', 'mood': 'comedy'}],
            'music_policy': {'mode': 'none'},
            'meme_policy': {'mode': 'off'},
            'audio_cues': [{'t': 0.5, 'asset_id': aid, 'event': 'boing'}],
        }
        with self.assertRaises(PermissionError):
            sound_director.prepare_audio_plan(str(proj), spec_off, runtime_root_override=rt)

        # 4. excluded_sfx_ids MUST block explicit USER-MEME-* even in auto mode!
        spec_excl = dict(spec_off, meme_policy={'mode': 'auto', 'excluded_sfx_ids': [aid]})
        with self.assertRaises(PermissionError):
            sound_director.prepare_audio_plan(str(proj), spec_excl, runtime_root_override=rt)

        # 5. Tampering promoted file on disk -> audit revokes promotion & resolve fails!
        pp = Path(rec['promoted_path'])
        pp.write_bytes(pp.read_bytes() + b'TAMPER')
        aud = sfx_meme_pack.audit_user_meme_pack(runtime_root_override=rt)
        self.assertEqual(aud['summary']['promoted_production_count'], 0)

    def test_use_sound_director_triggers_preflight_and_post_rejects_stale_plan(self):
        proj = self.tmp / 'proj_sd'
        proj.mkdir()
        spec = {
            'dur': 2.0,
            'use_sound_director': True,
            'music_policy': {'mode': 'none'},
            'shots': [{'t0': 0.0, 't1': 2.0, 'text': 'Hello'}],
        }
        (proj / 'timed.json').write_text(json.dumps(spec), encoding='utf8')
        import run as run_mod
        ap = run_mod.build_parser()
        args = ap.parse_args([str(proj), 'post'])
        runner = run_mod.Runner(str(proj), args, require_blender=False)
        self.assertTrue(runner._needs_audio_preflight(), 'use_sound_director-only project must trigger audio preflight')
        # Missing AUDIO_PLAN.json -> post fails closed
        with self.assertRaises(SystemExit) as cm:
            runner.post()
        self.assertIn('AUDIO_PLAN.json', str(cm.exception))
        # Stale/tampered AUDIO_PLAN.json -> post fails closed
        (proj / 'AUDIO_PLAN.json').write_text(json.dumps({'dur': 99.0, 'plan_sha256': 'deadbeef'}), encoding='utf8')
        with self.assertRaises(SystemExit) as cm2:
            runner.post()
        self.assertIn('Stale AUDIO_PLAN.json', str(cm2.exception))

    def test_missing_blender_fails_compile_but_allows_effective_config(self):
        proj = self.tmp / 'proj_nobl'
        proj.mkdir()
        (proj / 'timed.json').write_text(json.dumps({'dur': 1.0, 'shots': []}), encoding='utf8')
        env = {k: v for k, v in os.environ.items() if k != 'BLENDER'}
        # Point PATH to empty dir and hide blender by passing nonexistent BLENDER? No, detect_blender scans standard dirs,
        # so test Runner(..., require_blender=True) directly by monkeypatching detect_blender.
        import doctor
        import run as run_mod
        orig = doctor.detect_blender
        doctor.detect_blender = lambda: None
        try:
            ap = run_mod.build_parser()
            args_cfg = ap.parse_args([str(proj), '--print-effective-config'])
            r_cfg = run_mod.Runner(str(proj), args_cfg, require_blender=False)
            self.assertIsNone(r_cfg.blender)
            with self.assertRaises(SystemExit) as cm:
                r_cfg.compile()
            self.assertIn('Blender not found', str(cm.exception))
        finally:
            doctor.detect_blender = orig

    def test_skill_install_idempotence_preservation_verify_and_owned_uninstall(self):
        fake_home_anti = self.tmp / 'anti_skills'
        fake_home_codex = self.tmp / 'codex_skills'
        fake_home_anti.mkdir()
        fake_home_codex.mkdir()
        # Unrelated pre-existing user skill MUST remain untouched!
        other_skill = fake_home_anti / 'my-other-skill'
        other_skill.mkdir()
        (other_skill / 'SKILL.md').write_text('# Unrelated User Skill\n', encoding='utf8')

        rt = self.tmp / 'isolated_rt'
        runtime_paths.ensure_runtime_layout(rt)
        ovr = {'antigravity': [fake_home_anti], 'codex': [fake_home_codex]}

        # Dry run mutates nothing
        dry = install_skill.install_skills(agent='both', repo_root=REPO_ROOT, runtime_root_override=rt, dry_run=True, skill_roots_override=ovr)
        self.assertEqual(dry['status'], 'DRY_RUN')
        self.assertFalse((fake_home_anti / 'roblox-animation').exists())

        # Install twice (idempotence)
        r1 = install_skill.install_skills(agent='both', repo_root=REPO_ROOT, runtime_root_override=rt, skill_roots_override=ovr)
        r2 = install_skill.install_skills(agent='both', repo_root=REPO_ROOT, runtime_root_override=rt, repair=True, skill_roots_override=ovr)
        self.assertEqual(r1['engine_sha256'], r2['engine_sha256'])
        self.assertTrue((fake_home_anti / 'roblox-animation' / 'SKILL.md').is_file())
        self.assertTrue((fake_home_codex / 'roblox-animation' / 'SKILL.md').is_file())
        # Verify repo tracked symlinks untouched!
        git_stat = subprocess.check_output(['git', '-C', str(REPO_ROOT), 'status', '--porcelain', 'adapters/antigravity/scripts'], text=True)
        self.assertEqual(git_stat.strip(), '')

        # Verify both installed entrypoints directly
        ver = install_skill.verify_installed_skills(agent='both', repo_root=REPO_ROOT, runtime_root_override=rt, skill_roots_override=ovr)
        self.assertEqual(ver['status'], 'PASS', ver['failures'])

        # Uninstall owned only -> removes roblox-animation, preserves unrelated skill & repo files!
        un = install_skill.uninstall_owned_skills(agent='both', repo_root=REPO_ROOT, skill_roots_override=ovr)
        self.assertEqual(len(un['removed']), 2)
        self.assertFalse((fake_home_anti / 'roblox-animation').exists())
        self.assertFalse((fake_home_codex / 'roblox-animation').exists())
        self.assertTrue((other_skill / 'SKILL.md').is_file())
        self.assertTrue((REPO_ROOT / 'kit' / 'blox' / 'compile.py').is_file())

    def test_portable_manifest_export_and_parity_diff(self):
        rt = self.tmp / 'rt_mf'
        runtime_paths.ensure_runtime_layout(rt)
        mf_p = self.tmp / 'manifest_a.json'
        mf_a = bootstrap_runtime.export_portable_manifest(mf_p, repo_root=REPO_ROOT, runtime_root_override=rt)
        diff_same = bootstrap_runtime.compare_portable_manifests(mf_a, mf_a)
        self.assertEqual(diff_same['parity_status'], 'PARITY_MATCH')

        mf_b = json.loads(json.dumps(mf_a))
        mf_b['music']['items'] = [{'id': 'NCS-PHONK-01', 'source_sha256': 'a' * 64, 'status': 'READY_LOCAL_VERIFIED'}]
        diff_miss = bootstrap_runtime.compare_portable_manifests(mf_b, mf_a)
        self.assertEqual(diff_miss['parity_status'], 'PARITY_DIFF_DETECTED')
        self.assertEqual(diff_miss['music']['missing_locally_count'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
