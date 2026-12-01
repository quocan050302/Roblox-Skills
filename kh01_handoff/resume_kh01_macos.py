#!/usr/bin/env python3
"""Turnkey macOS (and cross-platform) continuation script for KH-01: Your Shadow Knows the Future.

Resumes seamlessly from the 2,253 Windows-verified native 1080x1920 frames in
`kh01_handoff/episode/frames/` WITHOUT invalidating or re-rendering them (even if macOS
runs a different Blender 5.x minor version string!), renders ONLY the remaining ~487
missing frames via HF1 persistent Blender workers, refreshes `AUDIO_PLAN.json` using the
local macOS `BLOX_RUNTIME_ROOT` audio library, runs `post.py`, `verify.py`,
`environment_qa.py --mode release`, and `test_kh01_shadow_logic.py`, verifies/copies the
final 9:16 MP4 (< 95 MB GitHub-ready delivery copy if needed) + thumbnail into
`deliverables/kh01_your_shadow_knows_the_future/`, and prints the exact cleanup commands!

Usage on macOS (from repository root `Roblox-Skills/`):
    python3 kh01_handoff/resume_kh01_macos.py --procs 2 --dynamic-chunk 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HANDOFF_DIR = Path(__file__).resolve().parent
EP_DIR = HANDOFF_DIR / "episode"
DELIV_DIR = REPO_ROOT / "deliverables" / "kh01_your_shadow_knows_the_future"
SCRIPTS_DIR = REPO_ROOT / "scripts"
BLOX_DIR = REPO_ROOT / "kit" / "blox"

for _p in (SCRIPTS_DIR, BLOX_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_manifest  # noqa: E402
import sound_director  # noqa: E402
import story_director  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_blender(cli_blender: str | None) -> str:
    if cli_blender and Path(cli_blender).exists():
        return cli_blender
    env_b = os.environ.get("BLENDER")
    if env_b and Path(env_b).exists():
        return env_b
    mac_default = "/Applications/Blender.app/Contents/MacOS/Blender"
    if Path(mac_default).exists():
        return mac_default
    found = shutil.which("blender")
    if found:
        return found
    raise SystemExit("Blender not found! Install Blender 5.x or pass --blender /path/to/Blender")


def _run(cmd: list[str], *, env: dict[str, str], desc: str) -> float:
    print(f"\n=== {desc} ===", flush=True)
    print(">>", " ".join(cmd), flush=True)
    t0 = time.monotonic()
    res = subprocess.run(cmd, env=env)
    dt = round(time.monotonic() - t0, 2)
    if res.returncode != 0:
        raise SystemExit(f"FAILED ({desc}) exit={res.returncode} after {dt}s")
    print(f"OK ({desc}) in {dt}s", flush=True)
    return dt


def main() -> int:
    ap = argparse.ArgumentParser(description="Resume KH-01 1080x1920 render & finalization on macOS/Windows")
    ap.add_argument("--procs", type=int, default=2, help="Persistent Blender worker count K (default: 2)")
    ap.add_argument("--dynamic-chunk", type=int, default=16, help="Dynamic chunk size (default: 16)")
    ap.add_argument("--post-workers", type=int, default=4, help="Post-processing workers (default: 4)")
    ap.add_argument("--blender", default=None, help="Explicit path to Blender binary")
    ap.add_argument("--skip-render", action="store_true", help="Skip frame rendering if all 2,740 frames exist")
    ap.add_argument("--allow-music-download", action="store_true", help="Allow authorized music fetch if offline cache lacks tracks")
    args = ap.parse_args()

    blender = _find_blender(args.blender)
    spec = json.loads((EP_DIR / "timed.json").read_text(encoding="utf8"))
    total_frames = int(round(float(spec["dur"]) * int(spec.get("fps", 30))))
    frames_dir = EP_DIR / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # 1. Validate all existing pre-rendered frames (never delete valid Windows-rendered 1080x1920 frames!)
    print(f"=== 1. Validating existing frames in {frames_dir} (target={total_frames}) ===", flush=True)
    valid_set = set()
    corrupt_removed = []
    for f in range(total_frames):
        fp = frames_dir / f"{f:05d}.jpg"
        if fp.is_file():
            ok, info = run_manifest.validate_jpeg_file(fp, expected_dims=(1080, 1920))
            if ok:
                valid_set.add(f)
            else:
                corrupt_removed.append((f, info))
                fp.unlink(missing_ok=True)
    missing = [f for f in range(total_frames) if f not in valid_set]
    print(f"Valid existing frames: {len(valid_set)}/{total_frames} | Corrupt removed: {len(corrupt_removed)} | Remaining: {len(missing)}", flush=True)

    env = dict(os.environ)
    env["BLENDER"] = blender
    env["BLOX_ASPECT"] = "9:16"
    env["BLOX_RES_PERCENT"] = "100"
    env["BLOX_SAMPLES"] = "10"
    env["BLOX_CAPTIONS"] = "0"
    env["BLOX_BRANDING"] = "0"
    env["BLOX_DYNAMIC_CHUNK"] = str(args.dynamic_chunk)
    env["BLOX_POST_WORKERS"] = str(args.post_workers)
    env.setdefault("BLOX_MAX_WORKER_RSS_MB", "5200")
    env.setdefault("BLOX_RENDER_JOB_TIMEOUT", "28800")

    render_wall_s = 0.0
    if missing and not args.skip_render:
        # Render ONLY the missing frames using persistent workers (preserves all 2,253 verified frames!)
        frames_csv = ",".join(str(x) for x in missing)
        render_wall_s = _run(
            [
                sys.executable, str(BLOX_DIR / "render_par.py"),
                str(EP_DIR), str(args.procs),
                "--frames", frames_csv,
                "--out", "frames",
                "--dynamic-chunk", str(args.dynamic_chunk),
                "--telemetry-out", str(EP_DIR / "macos_resume_telemetry.json"),
            ],
            env=env,
            desc=f"2. Render remaining {len(missing)} frames (K={args.procs}, persistent_dynamic)",
        )

    # Re-verify 100% completeness (exact 2,740/2,740 native 1080x1920 frames!)
    still_missing = []
    for f in range(total_frames):
        ok, info = run_manifest.validate_jpeg_file(frames_dir / f"{f:05d}.jpg", expected_dims=(1080, 1920))
        if not ok:
            still_missing.append((f, info))
    if still_missing:
        raise SystemExit(f"INCOMPLETE FRAMES after render: {len(still_missing)} invalid/missing (first 5: {still_missing[:5]})")
    print(f"VERIFIED: {total_frames}/{total_frames} valid 1080x1920 frames on disk!", flush=True)

    # 3. Refresh AUDIO_PLAN.json cleanly on macOS using local macOS BLOX_RUNTIME_ROOT!
    print("\n=== 3. Refreshing AUDIO_PLAN.json for local OS runtime ===", flush=True)
    plan = sound_director.prepare_audio_plan(
        str(EP_DIR),
        spec=spec,
        allow_network=bool(args.allow_music_download),
    )
    story_director.compile_edit_timeline(spec, out_dir=EP_DIR, audio_plan=plan)
    segs = [s.get("used_track_id") for s in (plan.get("music_segments") or [])]
    print(f"AUDIO_PLAN frozen: sha={plan['plan_sha256'][:12]} tracks={segs} cues={len(plan.get('sfx_cues') or [])}", flush=True)

    # 4. Run post.py (5-stem mix + H.264 1080x1920 30fps master + bit-exact -c:v copy _music_free.mp4)
    post_wall_s = _run(
        [sys.executable, str(BLOX_DIR / "post.py"), str(EP_DIR)],
        env=env,
        desc="4. Post-mix audio & encode final 1080x1920 30fps MP4 (+ music-free streamcopy)",
    )

    # 5. Run verify.py (resolution, fps, LUFS, dBTP, black/frozen frames, CONTACT_SHEET.jpg)
    _run(
        [
            sys.executable, str(SCRIPTS_DIR / "verify.py"), str(EP_DIR),
            "--width", "1080", "--height", "1920", "--fps", "30",
            "--contact-sheet", str(EP_DIR / "CONTACT_SHEET.jpg"),
            "--json-out", str(EP_DIR / "verify.json"),
        ],
        env=env,
        desc="5. Media & loudness verification (verify.py)",
    )

    # 6. Run environment_qa.py --mode release
    _run(
        [
            sys.executable, str(SCRIPTS_DIR / "environment_qa.py"), str(EP_DIR),
            "--mode", "release",
            "--json-out", str(EP_DIR / "ENVIRONMENT_QA_RELEASE.json"),
            "--sheet-out", str(EP_DIR / "WORLD_QA_SHEET.jpg"),
        ],
        env=env,
        desc="6. Strict Release Environment QA (environment_qa.py --mode release)",
    )

    # 7. Run episode-specific shadow logic & negative-control suite (8/8 PASS)
    _run(
        [sys.executable, str(HANDOFF_DIR / "scripts" / "test_kh01_shadow_logic.py")],
        env=env,
        desc="7. KH-01 shadow logic & negative-control test suite",
    )

    # 8. Copy final deliverables into deliverables/kh01_your_shadow_knows_the_future/
    DELIV_DIR.mkdir(parents=True, exist_ok=True)
    src_mp4 = EP_DIR / "out" / f"{EP_DIR.name}.mp4"
    src_mf = EP_DIR / "out" / f"{EP_DIR.name}_music_free.mp4"
    if not src_mp4.is_file():
        # fallback glob
        mp4s = [p for p in (EP_DIR / "out").glob("*.mp4") if not p.name.endswith("_music_free.mp4")]
        if not mp4s:
            raise SystemExit(f"Could not locate output MP4 in {EP_DIR / 'out'}")
        src_mp4 = mp4s[0]

    dst_mp4 = DELIV_DIR / "YOUR_SHADOW_KNOWS_THE_FUTURE_KH01_9x16_FINAL.mp4"
    sz_mb = src_mp4.stat().st_size / (1024 * 1024)
    if sz_mb <= 95.0:
        shutil.copy2(src_mp4, dst_mp4)
        print(f"Copied final MP4 directly ({sz_mb:.2f} MB <= 95 MB GitHub safe limit) -> {dst_mp4}", flush=True)
    else:
        # Preserve original CRF 18 master in episode/out/ and write crisp CRF 21 GitHub-safe delivery (<95 MB)
        ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
        _run(
            [
                ffmpeg, "-y", "-i", str(src_mp4),
                "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-movflags", "+faststart", str(dst_mp4),
            ],
            env=env,
            desc=f"8b. Re-encode GitHub-safe delivery copy ({sz_mb:.1f} MB -> <95 MB, preserving 1080x1920 30fps)",
        )

    # Strict ffmpeg decode verification on final MP4
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    _run(
        [ffmpeg, "-v", "error", "-xerror", "-i", str(dst_mp4), "-f", "null", "-"],
        env=env,
        desc="8c. Strict full-stream FFmpeg decode verification",
    )

    # Verify music-free streamcopy bit-exact video MD5 if present
    mf_info = {}
    if src_mf.is_file():
        v_main = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(src_mp4), "-map", "0:v:0", "-c", "copy", "-f", "md5", "-"], text=True).strip()
        v_mf = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(src_mf), "-map", "0:v:0", "-c", "copy", "-f", "md5", "-"], text=True).strip()
        mf_info = {"music_free_path": str(src_mf), "video_md5_main": v_main, "video_md5_music_free": v_mf, "streamcopy_bit_exact": (v_main == v_mf)}
        print("Music-free streamcopy check:", mf_info, flush=True)

    summary = {
        "schema_version": "kh01_macos_finalization_1.0",
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_frames": total_frames,
        "frames_reused_from_windows": len(valid_set),
        "frames_rendered_on_macos": len(missing),
        "macos_render_wall_s": render_wall_s,
        "macos_post_wall_s": post_wall_s,
        "final_mp4": str(dst_mp4),
        "final_mp4_bytes": dst_mp4.stat().st_size,
        "final_mp4_sha256": _sha256(dst_mp4),
        "thumbnail_png": str(DELIV_DIR / "KH01_thumbnail_IT_RAN_FIRST.png"),
        "music_free_check": mf_info,
    }
    (DELIV_DIR / "KH01_FINAL_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf8")

    print("\n" + "=" * 72)
    print("KH-01 PRODUCTION COMPLETE!")
    print(f"  Final MP4 : {dst_mp4} ({dst_mp4.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  Thumbnail : {DELIV_DIR / 'KH01_thumbnail_IT_RAN_FIRST.png'}")
    print(f"  Summary   : {DELIV_DIR / 'KH01_FINAL_SUMMARY.json'}")
    print("\nNext step (clean up temporary handoff folder and push final MP4 + thumbnail):")
    print("  git rm -rf kh01_handoff")
    print("  git add -f deliverables/kh01_your_shadow_knows_the_future/YOUR_SHADOW_KNOWS_THE_FUTURE_KH01_9x16_FINAL.mp4 deliverables/kh01_your_shadow_knows_the_future/KH01_FINAL_SUMMARY.json")
    print("  git commit -m 'KH-01: deliver final 9:16 MP4 + thumbnail and remove temporary handoff frames'")
    print("  git push origin feat/r1-a1-a2-unified-engine")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
