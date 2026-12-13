/**
 * Native kart animation state machine, reduced to the fields that feed
 * physics.
 *
 * The browser sets runtime.animationSlot from the kart animation controller
 * once per rendered simulation frame. applyLongitudinalForce reads that slot
 * and, while it is 2/4/5/6, multiplies the booster acceleration by
 * tuning.transAccelFactor instead of tuning.boostAccelFactor. A headless
 * environment that never sets the slot therefore uses a different booster
 * force than the game (1.534 vs 1.8597 for 疾影迅 #1587), and browser and
 * training trajectories diverge at the first boost animation transition.
 *
 * This module reproduces the controller's state subset:
 *   - states 0..6; the transform-boost slots are 2, 4, 5, 6.
 *   - charging = transform auto-charge above its speed threshold, or any
 *     booster physics state from 3 through 11.
 *   - charging enters state 1; state 1 lasts transformTime ms, then 2.
 *   - losing charge from 1/2 enters state 3; state 3 lasts one clip, then 0.
 *   - dual booster: state 2 -> 4 while charging, 4 -> 5 when the clip ends,
 *     4/5 -> 6 when dual mode is not 1/2 and physicsState is not 10,
 *     6 -> 2 when its clip ends.
 *
 * Values below were read from the live browser for 疾影迅 #1587:
 * kartView.visualConfig.transformTime = 700,
 * isTransformAutoCharge = true, autoChargeLowSpeed = 120,
 * animation.clips[0..6].maximum = 666.
 * They are assets of the vehicle model, not tunable physics parameters.
 */
const TRANSFORM_TIME_MS = 700;
const AUTO_CHARGE_LOW_SPEED_KMH = 120;
const IS_TRANSFORM_AUTO_CHARGE = true;
const CLIP_MAX_MS = [666, 666, 666, 666, 666, 666, 666];
const NEXT_STATE = { 1: 2, 6: 2, 3: 0, 4: 5 };

export class KartAnimationSlotMachine {
  state = 0;
  enteredAt = 0;
  durationOverride = 0;

  reset() {
    this.state = 0;
    this.enteredAt = 0;
    this.durationOverride = 0;
  }

  enter(state, timeMs, durationOverride = 0) {
    this.state = state;
    this.enteredAt = timeMs >>> 0;
    this.durationOverride = durationOverride;
  }

  /**
   * One game frame. `timeMs` is the same game-time value the browser's
   * presentation clock passes to the controller.
   */
  update(timeMs, charging, dualMode, physicsState) {
    const time = timeMs >>> 0;
    if (dualMode === 1 || dualMode === 2) {
      if (charging && this.state === 2) this.enter(4, time, TRANSFORM_TIME_MS);
    } else if (physicsState !== 10 && (this.state === 4 || this.state === 5)) {
      this.enter(6, time, 0);
    }
    if (charging && (this.state === 0 || this.state === 3)) {
      this.enter(1, time, TRANSFORM_TIME_MS);
    } else if (!charging && (this.state === 1 || this.state === 2)) {
      this.enter(3, time, 0);
    }
    return this.advance(time);
  }

  /** State 0 stays until the first charge; clips advance at their maximum. */
  advance(time) {
    if (this.enteredAt === 0) this.enteredAt = time;
    const maximum = this.durationOverride > 0
      ? this.durationOverride : CLIP_MAX_MS[this.state];
    const next = NEXT_STATE[this.state];
    if (maximum !== undefined && time - this.enteredAt >= maximum &&
        next !== undefined) {
      this.enter(next, time, 0);
    }
    return this.state;
  }

  /** The controller's charging predicate for one frame. */
  static charging(displaySpeedKmh, physicsState) {
    return (IS_TRANSFORM_AUTO_CHARGE && displaySpeedKmh > AUTO_CHARGE_LOW_SPEED_KMH) ||
      (physicsState > 2 && physicsState < 12);
  }
}

/**
 * Mirror the browser stage-update order: consume the frame's animation input,
 * advance the controller, and publish the slot back into the vehicle runtime.
 */
export function advanceKartAnimation(vehicle, machine, timeMs) {
  const input = vehicle.consumeKartAnimationInput();
  const physicsState = input ? input.physicsState : vehicle.runtime.physicsState;
  const displaySpeedKmh = input ? input.displaySpeedKmh : vehicle.runtime.cachedDisplaySpeedKmh;
  const dualMode = input ? input.dualMode : vehicle.runtime.dualBoosterMode;
  const charging = KartAnimationSlotMachine.charging(displaySpeedKmh, physicsState);
  const slot = machine.update(timeMs, charging, dualMode, physicsState);
  vehicle.setAnimationSlot(slot);
  return slot;
}
