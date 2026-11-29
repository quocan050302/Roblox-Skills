# Character Acting & Blocking Guide (`roblox-animation`)

## Layered Performance
`kit/blox/chars.py` and `kit/blox/compile.py` drive acting across independent layers:
1. **Locomotion & Blocking**: `at: [x, y]`, optional `walkTo: [x2, y2]`, `yaw`. Keep standing actors `>= 2.5` studs apart (or `>= 3.3` studs seated side-by-side on `park_bench_wide` at `x = ±1.65`).
2. **Body Poses & Transitions**: 6-frame `pose_mix` blending with independent outgoing/incoming phases.
   - Emotional/contact-aware poses: `sit_bench`, `sit_scared`, `comfort_sit`, `reach_shoulder`, `look_up`, `walk_isolated`, `hesitate`, `warm_smile_stand`, plus all 27 original gestures (`idle`, `walk`, `run`, `wave`, `point`, `talk`, `shrug`, `nod`, `headshake`, `flinch`, `slump`, `jump_joy`, `shock`, `clap`, etc.).
3. **Gaze & Eye-Line (`look_at`)**: Set `look_at: "<OtherActor>"` or `look_at: "<rule_id>"` so eyes and subtle head pitch/yaw track the target independently of lip-sync.
4. **Facial Emotions**: `neutral`, `happy`, `grin`, `sad`, `angry`, `shock`, `worried`, `think`, `smirk`, `scared`, `curious`, `isolated`, `fear`, `compassion`, `relief`.
5. **Speaker-Only Lip-Sync**: Set `speaker: "<ActorName>"` (or `"NARRATOR"`) on each shot. `voice_timing.json` ensures listeners stay closed-mouth while another character or the narrator speaks.

## Contact & Collision Tolerance
- Bench geometry (`park_bench_wide`): `6.4` studs wide, seat top `z = 1.45`, backrest `y = +0.62`, armrests at `x = ±2.95`. Seated poses (`sit_bench`, `sit_scared`, `comfort_sit`, `reach_shoulder`) calibrate `root_z` directly to `z = 1.45`.
- Intentional comforting contact (e.g., shoulder touch on `park_bench_wide`) may be tagged `contact_ok: true` on the actor/shot; unintended actor-to-actor collisions are reported in `clash.txt` (target: `0` unintended clash frames).
- Limitations: Stylized 15-bone blocky rig uses calibrated contact offsets rather than general dynamic physics or full-body foot-locking IK.
