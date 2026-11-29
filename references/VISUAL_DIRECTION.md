# Visual & Camera Direction Guide (`roblox-animation`)

## Framing & Aspect Composition
- **Portrait 9:16 (`1080×1920`)**: Default vertical short canvas. Head-attached diegetic rules automatically engage the camera headroom auto-guard in `kit/blox/compile.py` so glowing numbers stay inside mobile safe areas (`screen_y ∈ [0.12, 0.88]`).
- **Landscape 16:9 (`1920×1080`)**: Recompose natively via aspect-aware camera distance (`--aspect 16:9`), never crop a vertical render.

## Camera Vocabulary & Continuity
- **Establishing / Geography**: `est`, `ws`, `ws_track`, `ews`, `high`
- **Dialogue & Blocking**: `two`, `ms`, `mls`, `ots` (over-the-shoulder: `subject` is the character being looked AT from behind the foreground speaker), `pov`
- **Emotion & Payoff**: `mcu`, `cu`, `react`, `ecu`
- **Detail / Symbolic Inserts**: `ins` (focuses on `focus: "<prop_or_rig_id>"`)
- **Motivated Moves**: `lock`, `creep`, `push`, `pull_out`, `orbit`, `track_down`, `whip_push`, `drift`, plus optional `rack_to: "<entity_id>"` for motivated DOF rack focus.
- **Anti-Patterns to Avoid**: Never build an edit out of identical zoom-in shots; keep 180-degree eye-line consistency across dialogue cuts; verify final camera obstruction after dolly/drift.

## Lighting & Atmosphere Moods
- `sunny`: Crisp daylight establishing and school exterior/city clarity.
- `rainy`: Cool moody overcast (`wet=1.0`, controlled fog and specular) paired with `weather: "rain"` (3D diagonal rain streaks) and balanced bloom so red urgent digits stay razor-legible.
- `warm_relief` / `golden`: Soft warm sun shift (`sun_strength` boost, golden fill) reserved for emotional release, smiles, and climactic understanding.
- `dramatic` / `night` / `twilight`: Controlled high-contrast mystery or speculation inserts without crushing faces into black.

## Clean Output Policy
- Default `captions=False`, `branding=False` across both Antigravity and Codex. In-world logos/signs (`props.brand_objects()`) are automatically excluded when branding is OFF. Diegetic 3D world rules (timers, counters) remain visible because they are part of the 3D story world.
