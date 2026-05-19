# T800 Virtual Elastic Band Implementation Plan

## Goal

Add a Unitree-style virtual elastic band to the MuJoCo simulation path for `t800`, applying an upward external assistive force to `LINK_BASE` during startup, standing, and debugging. The purpose is to reduce fall risk in simulation without introducing XML-level tendon or rope modeling.

This document records the implementation plan only. It does not include code changes.

## Default Target

- Primary robot: `t800`
- Default startup command: `./scripts/run_mujoco.sh t800`
- Default model entry: `assets/resource/t800.xml`
- Default attached body: `LINK_BASE`

## Scope

### In Scope

- Add elastic band logic in `simulation/mujoco/main.cc`
- Target the current MuJoCo simulation runtime used by `t800`
- Apply external force through `d->xfrc_applied`
- Add keyboard controls matching `unitree_mujoco`
- Keep a generic `LINK_BASE` lookup path so other models can naturally benefit if compatible

### Out of Scope

- No XML tendon, cable, or rope modeling
- No new YAML or config file in v1
- No robot-specific branching for `pm01_edu` in v1
- No controller redesign or balance-policy changes

## Planned Behavior

Implement Unitree-style elastic band behavior in `simulation/mujoco/main.cc` with the following fixed parameters:

- World anchor point: `{0, 0, 3}`
- Initial rope length: `0.0`
- Stiffness: `200`
- Damping: `100`
- Force application target: `d->xfrc_applied[6 * LINK_BASE_body_id + 0..2]`

The elastic band should:

- Compute the vector from `LINK_BASE` to the world anchor
- Use rope length, stiffness, and damping to produce a spring-damper assistive force
- Write only translational force components into `xfrc_applied`
- Allow live enable/disable and rope length adjustment from the keyboard

## Compatibility Strategy

v1 should not special-case different robot models. Instead:

- Resolve the attached body by `mj_name2id(m, mjOBJ_BODY, "LINK_BASE")`
- If `LINK_BASE` is found, enable elastic band support for the current model
- If `LINK_BASE` is not found, print an error and disable elastic band logic safely

This keeps `t800` as the default validation target while preserving possible compatibility with `pm01_edu`.

## Keyboard Controls

Follow the same interaction style as `unitree_mujoco`:

- `7` or `Up Arrow`: shorten rope length and increase pull
- `8` or `Down Arrow`: lengthen rope and reduce pull
- `9`: toggle elastic band on or off

The new shortcuts must not break existing MuJoCo controls, including:

- Pause
- Reset
- Camera movement
- Mouse interaction

## Implementation Notes

Suggested implementation structure inside `simulation/mujoco/main.cc`:

1. Add state variables for:
   - elastic band enabled flag
   - current rope length
   - world anchor position
   - stiffness and damping constants
   - resolved `LINK_BASE` body id
2. Resolve `LINK_BASE` body id after model load
3. If body lookup fails, log an error and permanently disable the feature for that run
4. During each simulation step:
   - read the current `LINK_BASE` position and linear velocity
   - compute spring-damper force toward the anchor
   - write the XYZ force into `d->xfrc_applied`
5. Extend keyboard handling for `7`, `8`, and `9`
6. Preserve existing simulation input handling and event flow

## Validation Plan

### Build

```bash
cd /home/kyx/robot/mimic/engineai/engineai_robotics_native_sdk
./scripts/build_mujoco.sh
```

### Run

```bash
./run.sh t800
./scripts/run_mujoco.sh t800
```

### Checkpoints

- `t800` receives upward elastic assistance after startup
- Pressing `9` disables the assistive force
- Pressing `7` shortens the rope and increases visible lifting effect
- Pressing `8` lengthens the rope and reduces assistance
- Existing MuJoCo pause, reset, camera, and mouse controls continue to work

## Assumptions

- `t800` is the primary acceptance target
- `pm01_edu` is only a natural compatibility target in v1
- This is a code-level external force implementation, not an XML-level physical rope
- Hard-coded Unitree-style parameters are acceptable for v1
- If tuning becomes frequent later, parameters can be migrated into configuration

## Files Expected To Change During Implementation

- `simulation/mujoco/main.cc`

## Deliverable

Save this plan as:

- `docs/t800_elastic_band_plan.md`
