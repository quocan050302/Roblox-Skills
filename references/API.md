# Shot List API Reference (`shots.py` -> `timed.json`)

Every capability from the original Beta Version Blox Studio engine is preserved (`[ORIGINAL]`). New capabilities added for the reusable Antigravity skill are explicitly tagged `[ENHANCED]`.

## 1. Top-Level `timed.json` Keys

| Key | Origin | Meaning |
| :--- | :--- | :--- |
| `dur` | `[ORIGINAL]` | Total duration in seconds (automatically updated by `voice` step). |
| `cast` | `[ORIGINAL]` | `{name: look_dict}` character definitions. |
| `shots` | `[ORIGINAL]` | Contiguous list of shot dicts (`t0` of next == `t1` of previous). |
| `music` | `[ORIGINAL]` | `[[fraction_or_shot_idx, mood], ...]` (`playful`, `warm`, `triumph`, `suspense`, `dark`, `sad`, `hit`, `none`). |
| `keys` | `[ORIGINAL]` | Emphasis words highlighted in yellow when captions are enabled. |
| `places` | `[ORIGINAL]` | Custom rooms or outdoor worlds (`{name: place_spec}`). |
| `things` | `[ORIGINAL]` | Custom static blocky prop assemblies (`{name: [parts...]}`). |
| `voice` / `voice_speed` | `[ORIGINAL]` | Default Kokoro voice (`af_heart`, `am_puck`, `am_michael`, etc.) and speaking speed (`1.0`–`1.2`). |
| `aspect` | `[ENHANCED]` | `'9:16'` (`1080x1920`, default) or `'16:9'` (`1920x1080`). |
| `captions` | `[ENHANCED]` | Boolean; `false` by default (opt-in word captions). |
| `branding` | `[ENHANCED]` | Boolean; `false` by default (opt-in Beta Version prints/watermark/end card). |
| `tight_timing` | `[ENHANCED]` | Boolean; trims excess TTS silence and tightens shot transitions (`pad_in=0.04`, `pad_out=0.12`). |
| `room_tone` | `[ENHANCED]` | Boolean (`true` by default in enhanced post); adds controlled `-42 LUFS` ambient room tone to eliminate sterile digital silence. |
| `anim_props` | `[ENHANCED]` | Procedural animated 3D props & VFX rigs (e.g., `magnet_pipe_rig`, `cutaway_eddy_rig`, or generic animated part tracks) keyframed per shot in `compile.py`. |

## 2. Cast Look (`[ORIGINAL]` + `[ENHANCED]` branding toggle)

- Colours (RGB `0..1`): `skin`, `shirt`, `pants`, `shoes`, `hair_color`, `cap_color`, `tie_color`, `apron_color`.
- `hair`: `short`, `curly`, `spiky`, `cap`, `long`, `pigtails`, `bald`, `bun`, `grey_old`.
- `height`: `1.0` adult (~5.5 studs tall), `~0.8` kid.
- `extras`: `glasses`, `collar`, `tie`, `pocket`, `apron`, `cardigan`.
- `sleeves`: `short` or `long`.

## 3. Shot Keys

| Key | Origin | Meaning |
| :--- | :--- | :--- |
| `t0`, `t1` | `[ORIGINAL]` | Start and end time (seconds). |
| `text` | `[ORIGINAL]` | Spoken dialogue line (parenthetical/bracketed words are skipped by TTS). |
| `voice`, `voice_speed` | `[ORIGINAL]` / `[ENHANCED]` | Per-shot Kokoro voice override (multi-character dialogue) and optional per-shot speed. |
| `set` | `[ORIGINAL]` | Place name: built-in (`Street`, `Kitchen`, `Gym`, `MusicRow`, `TownPool`), preset (`Bedroom`, `Hallway`, `Classroom`, `LivingRoom`, `Store`, `Office`, `Bathroom`, `Park`, `Backyard`, `Playground`), or custom in `places`. |
| `cam` | `[ORIGINAL]` | `ews`, `ws`, `mls`, `ms`, `two`, `mcu`, `cu`, `ecu`, `ots`, `low`, `worm`, `ground`, `high`, `top`, `pov`, `ins`. |
| `subject` | `[ORIGINAL]` | Actor name framed by camera. |
| `focus` | `[ORIGINAL]` | Anchor or prop name for `cam='ins'` or `cam='ecu'`. |
| `mood` / `moodx` | `[ORIGINAL]` | `sunny`, `storm`, `night` (and `[x0, x1]` blend across shot). |
| `move` | `[ORIGINAL]` + `[ENHANCED]` | Original: `creep`, `push`, `reveal_push`, `crash_in`, `drift`, `lock`. Enhanced: `orbit`, `track_down`, `pull_out`, `whip_push`. |
| `side` | `[ORIGINAL]` | `1` or `-1` camera side offset. |
| `aimUp`, `flash`, `impact` | `[ORIGINAL]` | Aim upward for sky FX; lightning flash + camera kick at `impact` seconds. |
| `sfx` | `[ORIGINAL]` + `[ENHANCED]` | `['name@dt', ...]`. Original 23 SFX (`whoosh`, `whoosh_up`, `whoosh_down`, `pop`, `boing`, `ding`, `impact`, `boom`, `riser`, `scratch`, `bell`, `thunder`, `rain`, `correct`, `cash`, `heartbeat`, `glitch`, `tick`, `snap`, `squeak`, `drop`, `click`, `stamp`) + Enhanced procedural physics/lab SFX (`metal_clank`, `mag_hum`, `eddy_whir`, `spark_zap`, `whoosh_soft`). |
| `cam_offset` / `target_offset` | `[ENHANCED]` | Optional `[dx, dy, dz]` framing trim for hero close-ups and prop inserts. |
| `anim_state` | `[ENHANCED]` | Per-shot control dict driving `anim_props` (e.g., `bolt_drop`, `magnet_fall`, `eddy_glow`, `force_arrows`, `orbit_sparks`). |
| `pad_in`, `pad_out`, `min_dur` | `[ENHANCED]` | Per-shot dialogue timing controls. |

## 4. Actor Keys (Inside `shot['actors']`)

| Key | Origin | Meaning |
| :--- | :--- | :--- |
| `who`, `at`, `walkTo`, `yaw` | `[ORIGINAL]` | Actor name, floor `[x, y]`, walk target `[x, y]` (foot-locked), facing degrees (`0` = toward `-Y` camera). |
| `anim` / `animAt` | `[ORIGINAL]` + `[ENHANCED]` | Original 17: `idle`, `talk`, `walk`, `run`, `point`, `shrug`, `shock`, `scared`, `cheer`, `eat`, `cross_arms`, `think`, `sad`, `angry`, `wave`, `sit`, `facepalm`. Enhanced 10 (`pose_mix` smooth-blended): `nod`, `headshake`, `flinch`, `slump`, `jump_joy`, `surrender`, `head_tilt`, `what`, `clap`, `lean_in`. |
| `face` / `faceAt` | `[ORIGINAL]` | 12 expressions (`neutral`, `smile`, `grin`, `laugh`, `shock`, `scared`, `sad`, `worried`, `angry`, `smug`, `think`, `blink`) with automatic 3-frame event blinks. |
| `talk` | `[ORIGINAL]` | `[t_start, t_end]` enables syllable/vowel lip-sync (`A`, `O`, `E`, `M`) synced to `words.json`. |
| `look` | `[ORIGINAL]` | `[x, y]` eye direction (`-1..1`), with automatic nervous eye darts on `scared`/`worried`/`think`/`shock`. |
| `fx` | `[ORIGINAL]` | `['name@t', ...]`: `drizzle`, `raincloud`, `storm`, `bigstorm`, `bolt`, `smoke`, `crumbs`. |
