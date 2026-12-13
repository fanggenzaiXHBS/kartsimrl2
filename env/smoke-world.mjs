import { loadKartSimWorld } from "./world.mjs";
import path from "node:path";
import { NATIVE_SRC } from "./native.mjs";

const world = await loadKartSimWorld();
console.log(JSON.stringify({
  track: world.trackId,
  lapTarget: world.lapTarget,
  lapLength: world.lapPath.lapLength,
  sections: world.lapPath.path.length,
  first: world.lapPath.firstSection,
  last: world.lapPath.lastSection,
  start: world.start,
  startPos: world.frameAtDistance(0).position,
  vehicleTuningKeys: Object.keys(world.vehicleConfig.tuning).length,
}, null, 2));

const vehicle = world.createVehicle();
const { DrivingInputAccumulator, DrivingAction } = await import(
  path.join(NATIVE_SRC, "input/driving-input.ts"));
const input = new DrivingInputAccumulator();
let nowMs = 0;
function update(events) {
  input.dispatch(events, () => {});
  nowMs += 4;
  vehicle.update(nowMs, input.snapshot(), world.track);
  world.track.runOuterRoutePass(vehicle, vehicle.body.position, vehicle.body.position, () => {});
}
for (let i = 0; i < 250; i += 1) {
  update(i === 0 ? [{ action: DrivingAction.Forward, down: true }] : []);
}
const route = world.track.getRouteState(vehicle);
const p = vehicle.body.position;
console.log(JSON.stringify({
  nowMs,
  position: { x: +p.x.toFixed(2), y: +p.y.toFixed(2), z: +p.z.toFixed(2) },
  speed: +vehicle.cachedSpeedKmh?.() ?? null,
  displaySpeed: vehicle.displaySpeedKmh?.(),
  route: { section: route.section, lap: route.lap, distance: +route.distance.toFixed(2) },
  state: { nitro: vehicle.state.nitro, drift: vehicle.state.drifting },
  physicsState: vehicle.runtime.physicsState,
  grounded: vehicle.wheels.grounded,
}));
