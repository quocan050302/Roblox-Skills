# Visible World Rules Reference (`roblox-animation`)

## Core Principle: Generic Declarative State Machine
Never hardcode story-specific rules (timers, coins, chains) inside `compile.py`. Author every visible rule declaratively inside `timed.json["world_rules"]` using `kit/blox/world_rules.py`, `kit/blox/attachments.py`, and `kit/blox/anim_fx.py`.

## Supported Rule Modes
- `countdown`: Integer ticking countdown (`mm:ss`, `ss`, or `number`) anchored to global timeline (`start_t` or `start_anchor: "shot:N+dt"`). Preserves exact state continuously across cuts without resetting. Supports `urgent_threshold`, `urgent_color`, `auto_dissolve_at_zero`, `zero_hold_s`, and shimmering 3D dissolve particles (`dissolve_color`).
- `counter`: Integer/currency counter (`currency`, `number`, `prefix`, `suffix`) driven by `add` / `set` events (e.g., `$0 -> $100 -> $200` on each lie or promise).
- `symbol` / `text`: World-space 3D diegetic icon/badge or text state switched via `set_symbol` / `set_text` / `set_color` / `hide` / `show` / `dissolve`.

## Critical Semantic Rules
1. **Absence != Zero**: An entity with `present: false` (`initial_value: null`) renders **nothing** (never `00:00` or `0`). Verify absence mathematically via `scene_metrics.json` (`visible == false`).
2. **Real 3D World-Space Geometry**: Diegetic rule displays are genuine 3D Blender objects attached to evaluated pose bones (`arm.matrix_world @ pb.tail`) with dark-glass contrast backing and subtle billboard orientation — NOT post-render 2D caption overlays.
3. **Continuous Time Across Cuts**: If a countdown starts at `5` seconds on shot `k` and spans shots `k..k+2`, set ONE `start_t` (or `start_anchor`) so `5 -> 4 -> 3 -> 2 -> 1 -> 0 -> dissolve` runs continuously in real timeline seconds with exact 1 Hz audio ticks.
4. **Seeded Background Crowd**: Use `crowd: [...]` with deterministic `seed`, bounded cast count, per-actor `rule_badge`, and staggered phase offsets so crowded city/school scenes establish the world rule immediately in the first 3 seconds.
