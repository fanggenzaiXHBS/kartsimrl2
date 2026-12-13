/**
 * Five-head discrete action space → native DrivingInputAccumulator events.
 *
 *   direction 4: none / left / right / both
 *   throttle  3: accelerate / release / brake
 *   drift     2: off / on
 *   nitro     2: off / on   (ordinary booster, press edge)
 *   instant   2: off / on   (三段/迅加速, press edge)
 *
 * Nothing here changes physics: key edges are fed to the native accumulator
 * exactly like browser keydown/keyup events.
 */
import path from "node:path";
import { NATIVE_SRC } from "./native.mjs";

const { DrivingAction, DrivingInputAccumulator } = await import(
  path.join(NATIVE_SRC, "input/driving-input.ts"));

export { DrivingAction, DrivingInputAccumulator };

export const ACTION_DIMS = [4, 3, 2, 2, 2];
export const ACTION_HEAD_NAMES = ["direction", "throttle", "drift", "nitro", "instant"];

export function createInput() {
  return new DrivingInputAccumulator();
}

const clampIndex = (value, size) => {
  const v = Math.trunc(Number(value));
  return Number.isFinite(v) ? Math.min(size - 1, Math.max(0, v)) : 0;
};

/** Normalise one raw action tuple into integer indices. */
export function normalizeAction(action) {
  return [
    clampIndex(action?.[0], ACTION_DIMS[0]),
    clampIndex(action?.[1], ACTION_DIMS[1]),
    clampIndex(action?.[2], ACTION_DIMS[2]),
    clampIndex(action?.[3], ACTION_DIMS[3]),
    clampIndex(action?.[4], ACTION_DIMS[4]),
  ];
}

function desiredKeys(a) {
  const [direction, throttle, drift] = a;
  return {
    left: direction === 1 || direction === 3,
    right: direction === 2 || direction === 3,
    forward: throttle === 0,
    reverse: throttle === 2,
    drift: drift === 1,
  };
}

/**
 * Apply one decision tick's keys. Rising edges of the impulse keys (nitro /
 * instant) fire exactly once per press, mirroring a held keyboard key.
 */
export function applyAction({ vehicle, input, previousAction, action, nowMs = 0,
  startBoosterWindow = false, effects }) {
  const a = normalizeAction(action);
  const prev = normalizeAction(previousAction ?? [0, 1, 0, 0, 0]);
  const want = desiredKeys(a);
  const held = desiredKeys(prev);
  const events = [];
  const push = (actionId, down) => events.push({ action: actionId, down });

  // Releases first (drift before steering so the drift chord sees the same
  // rawDriftHeld as the browser key-up order).
  if (held.drift && !want.drift) push(DrivingAction.Drift, false);
  if (held.forward && !want.forward) push(DrivingAction.Forward, false);
  if (held.reverse && !want.reverse) push(DrivingAction.Reverse, false);
  if (held.left && !want.left) push(DrivingAction.SteerLeft, false);
  if (held.right && !want.right) push(DrivingAction.SteerRight, false);

  // Presses: throttle, steering, then drift (drift-start needs rawSteer != 0).
  if (!held.forward && want.forward) push(DrivingAction.Forward, true);
  if (!held.reverse && want.reverse) push(DrivingAction.Reverse, true);
  if (!held.left && want.left) push(DrivingAction.SteerLeft, true);
  if (!held.right && want.right) push(DrivingAction.SteerRight, true);
  if (!held.drift && want.drift) push(DrivingAction.Drift, true);

  const nitroEdge = a[3] === 1 && prev[3] === 0;
  const instantEdge = a[4] === 1 && prev[4] === 0;
  if (nitroEdge) {
    push(DrivingAction.UseItemOrBooster, true);
    push(DrivingAction.UseItemOrBooster, false);
  }
  if (instantEdge) {
    push(DrivingAction.GaugeState, true);
    push(DrivingAction.GaugeState, false);
  }

  input.dispatch(events, (effect) => {
    effects?.push(effect.kind);
    switch (effect.kind) {
      case "forward-down": case "forward-up": case "reverse-down": case "reverse-up":
      case "drift-start": case "drift-stop": case "use-item-or-booster":
      case "reorder-items": case "reset": case "instant-acceleration":
        vehicle.handleDrivingCommand(effect, input.snapshot());
        if (effect.kind === "forward-down") {
          // Race start: the browser routes the GO-window forward press through
          // startRaceBooster; reproduce that rule for start-line episodes.
          if (startBoosterWindow) vehicle.startRaceBooster();
          vehicle.startPlayBooster?.(input.snapshot());
        } else if (effect.kind === "forward-up" && startBoosterWindow) {
          vehicle.startRaceBooster();
        }
        break;
      default:
        break;
    }
  });
  return a;
}

/** Encode the previous action as a stable 13-wide one-hot block. */
export const PREVIOUS_ACTION_DIM = ACTION_DIMS.reduce((sum, size) => sum + size, 0);
export function encodePreviousAction(values, action) {
  const a = normalizeAction(action ?? [0, 1, 0, 0, 0]);
  let cursor = 0;
  for (let i = 0; i < ACTION_DIMS.length; i += 1) {
    for (let k = 0; k < ACTION_DIMS[i]; k += 1) {
      values[cursor] = a[i] === k ? 1 : 0;
      cursor += 1;
    }
  }
  return cursor;
}
