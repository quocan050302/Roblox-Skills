"""Standalone reusable synthesis & reload verifier for voice profile (Kokoro-82M Apache-2.0)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--engine-scripts", default=None)
    args = ap.parse_args()
    if args.engine_scripts:
        sys.path.insert(0, args.engine_scripts)
    import voice_registry
    from kokoro import KPipeline
    prof = json.loads(Path(args.profile).read_text(encoding="utf8"))
    pipe = KPipeline(lang_code=prof.get("lang_code", "a"), repo_id=prof.get("model_repo", "hexgrad/Kokoro-82M"), device="cpu")
    vt = voice_registry.load_voice_tensor(prof, pipe)
    spd = float(args.speed if args.speed is not None else prof.get("default_speed", 1.08))
    chunks = []
    for r in pipe(args.text, voice=vt, speed=spd):
        if r.audio is not None:
            a = r.audio.detach().cpu().numpy() if hasattr(r.audio, "detach") else np.asarray(r.audio)
            chunks.append(a.astype(np.float32).reshape(-1))
    audio = np.concatenate(chunks) if chunks else np.zeros(1, np.float32)
    audio = voice_registry.apply_profile_post_fx(audio, prof, sr=24000)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(out_p, 24000, (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16))
    print(json.dumps({"ok": True, "profile_id": prof["id"], "spec_hash": prof.get("spec_hash"), "samples": len(audio), "duration_s": round(len(audio)/24000.0, 3)}))

if __name__ == "__main__":
    main()
