# KartSim 纵向动力学与加速状态机完整地图（driving/）

> 只读研究：没有运行游戏、训练或评测；没有修改 ../KartSim 下任何文件。
> 所有数值要么直接来自源码/配置，要么由公式推导（f32 循环用 /tmp 下的独立算术脚本复算）。
> 没有把握的地方标了 **不确定**。

## 0. 口径

### 0.1 路径缩写

- `driving/…` = ../KartSim/client/src/driving/…
- `vehicle/…`、`input/…`、`timeattack/…`、`generated/…` = ../KartSim/client/src/ 下同名目录
- `env/…` = ./env/…
- `data/vehicle-config-1587.json` = ./data/vehicle-config-1587.json

### 0.2 单位、坐标、f32

- 物理坐标：x = 右，y = 纵深，z = −竖直（重力 `runtime.gravity = (0, −58.80000305175781, 0)`，driving/initial-state.ts:265）。初始姿态 `right=(1,0,0) forward=(0,0,1) up=(0,1,0)`（driving/initial-state.ts:31-40）。
- 长度 m，速度 m/s；显示速度 `cachedDisplaySpeedKmh = |v| × 3.5999999046325684`（driving/collision-gauges.ts:229-238）。
- 力 N（游戏单位），质量 `mass = 100`（driving/continuous-motion.ts:278-281），所以 1 N = 0.01 m/s²。加速度 = F/100。
- 轮胎力用的“重力”是 `massGravityForce = mass × 9.8 = 980`（driving/initial-state.ts:264），与悬挂用的 58.8 不是同一个数。
- 所有标量都经 `Math.fround`（f32）。切片秒数 `seconds = fround(fround(sliceMs) × fround(0.001))`，2 ms 切片 = 0.0020000000949949026（driving/frame-update.ts:97）。
- 一个 4 ms 的 headless 帧覆盖模拟时间 [T, T+4]，切成 2 个 2 ms 切片（vehicle/frame-clock.ts:33-43）。

### 0.3 车辆参数（kart 1587，data/vehicle-config-1587.json 的 `tuning` / `dimensions`）

| 字段 | 值 | 字段 | 值 |
|---|---|---|---|
| mass | 100 | forwardAccel | 2304 |
| backwardAccel | 1825 | dragFactor | 0.6629999876022339 |
| airFriction | 3 | gripBrake / slipBrake | 2070 / 1415 |
| boostAccelFactor | 1.5339999198913574 | transAccelFactor | 1.8597400188446045 |
| driftBoostMulAccelFactor | 1.4199999570846558 | dualMulAccelFactor | 1.0700000524520874 |
| instAccelFactor | 1.190000057220459 | driftEscapeForce | 4916 |
| startForwardAccelSpeed | 3955.555908203125 | startBoosterTimeSpeed | 1400 |
| normalBoosterTime | 3112 | teamBoosterTime | 4350 |
| driftBoostTick | 500 | driftTrigTime | 0.20000000298023224 |
| driftTrigFactor / driftSlipFactor | 0.2 / 0.2 | frontGripFactor / rearGripFactor | 5 / 5 |
| maxSteerDeg | 10 | steerConstraint | 25.468000411987305 |
| cornerDrawFactor | 0.25300002098083496 | driftLeanFactor / steerLeanFactor | 0.06 / 0.01 |
| driftMaxGauge | 3860 | driftGaugeFactor | 2 |
| driftGaguePreservePercent | 0.7 | driftGaugeReset | **缺失（undefined）** |
| chargeBoostBySpeed / Added | 350 / 350 | autoChargeLowSpeed | 120 |
| instAccelGaugeLength / MinUsable | 2000 / 400 | chargeInstAccelGaugeByGrip / ByBoost / ByBoostAdded | 0.07 / 0.02 / 0.03 |
| chargeInstAccelGaugeByWall / Added | 0.15 / 0.09 | instAccelGaugeCooldownTime | 3000 |
| instAccelGaugeMinVelBound / MinVelLoss | 0 / 50 | wallCollGaugeCooldownTime | 3000 |
| wallCollGaugeMinVelBound / MaxVelLoss / MinVelLoss | 200 / 200 / 50 | chargerSystemBoosterUseCount / UseTime | 5 / 3750 |
| dualBoosterTickMin / Max | 20 / 30 | dualTransLowSpeed | 100 |
| speedSlotCapacity | 2 | useTransformBooster | true |
| suspensionSpring | 2940.000244140625 | suspensionPositiveDamping / NegativeDamping | 0 / 588.0000610351562 |
| wheelPosition | 0.800000011920929 | motorcycleType | false |
| rawHalfWidth / rawHalfLength / rawHeight | 0.7209749817848206 / 0.9691219925880432 / 1 | chargerEnabled / dualBoosterEnabled | true / true |

headless 构造是 `new AL(vehicleConfig.tuning, vehicleConfig.dimensions)`（env/world.mjs:150），即 `teamBooster=false, teamBoosterDirect=false, externalTeamGauge=false, speedRaceMode=undefined, lteMotion=undefined, giant=undefined, checkClientFramerate=false`（generated/driving.js:48）。

### 0.4 对“已知”清单的核对

| 已知 | 结论 |
|---|---|
| 任意帧切成 2 ms 步 | 正确（vehicle/frame-clock.ts:39-43）。帧长 > 500 ms 被截到 500 ms（:33-34）。 |
| 小喷窗口 0.5 s、系数 1.534 × 1.42 = 2.18、无冷却、forward-up 清状态 | 正确（driving/steering-tires.ts:319-323；driving/vehicle-commands.ts:112-121, 138-146）。**修正**：实际持续 249 切片 = 498 ms，不是 500 ms（见 §3.2）。forward-up 不清 state 13–16（driving/vehicle-commands.ts:123）。 |
| 氮气 3112 ms，槽 2/4/5/6 时 1.8597，否则 1.534 | 正确（driving/continuous-motion.ts:166-172）。**修正**：实际 1555 切片 = 3110 ms。 |
| dual 自动、×1.07、20–30 % | 基本正确，但精确时刻是**按下后 936 ms**（阈值 933 ms，headless 4 ms 帧），就绪窗口 622–933 ms（driving/booster-state.ts:183-196）。 |
| 侧滑中 drive = driftEscapeForce 4916 × 系数 | 正确（driving/continuous-motion.ts:187），且它**覆盖**起步加速力。 |
| 速度充气 350/s，state 0、不漂移、≥120 km/h，充能器 +350 | 正确（driving/contact-preparation.ts:83-95；driving/motion-state.ts:62-79）。 |
| X：2000 / 400 / 1000/s / ×1.19（<200 ×2）/ 140、40、+60 | 正确（driving/vehicle-commands.ts:108-111；driving/collision-gauges.ts:92-110；driving/continuous-motion.ts:180-186）。 |
| 充能器：每 5 次氮气后 3.75 s | 正确（driving/booster-state.ts:93-119）。 |
| 阻力 ≈ 3v + 0.5v² | **修正**：是 `(3 + 0.663·|v|)·v` N（airFriction 3，dragFactor 0.663；driving/continuous-motion.ts:250-266）。平路无坡度 grip 极速 56.731 m/s = 204.23 km/h。 |

---

## 1. 一次 `vehicle.update` 的精确顺序

`vehicle.update(nowMs, input, track)` 就是 `advanceVehicleFrame`（generated/driving.js:107 → driving/frame-update.ts:56）。

### 1.1 帧级（driving/frame-update.ts:56-118）

| # | 行 | 动作 | 备注 |
|---|---|---|---|
| 1 | :62 | `clock.advance(ms)` | `nowMs = trunc(ms)>>>0`；`elapsedMs = (lastMs != 0 && now > lastMs) ? min(now − lastMs, 500) : 0`；切片 = 若干 2 ms + 可能的 1 ms 余数（vehicle/frame-clock.ts:19, 33-43）。**now ≤ lastMs 或 lastMs = 0 时本帧 0 切片**。 |
| 2 | :64-65 | `currentUpdateMs = nowMs`；`currentReverseSnapshot = input.reverse` | 计时锚点。 |
| 3 | :66-67 | 暂存 `liveForwardAccel` / `liveDragFactor` | 帧末恢复（:89-90, :105-106），所以 점프 路面调参只在本帧有效。 |
| 4 | :69 | `applyJumpSurfaceTuning()` | 路面 `점프` → `liveForwardAccel = 6000`、`liveDragFactor = 0.5`（driving/contact-preparation.ts:98-102）。本赛道没有。 |
| 5 | :70-73 | 清 `collisionMotionHit / collisionMotionStrength / landingMotionTrigger / landingShockAudioStrength` | 碰撞标志每帧重置。 |
| 6 | :74 | `updateEventGravity(nowMs)` | 事件重力 1 s 后复位（driving/visual-scale.ts:181-192）。 |
| 7 | :75 | `updateInstantWallCharge(nowMs)` | 结算 500 ms 撞墙掉速窗口（driving/collision-gauges.ts:113-136）。 |
| 8 | :95 | `updateObstacleSuppressionTimer(elapsedMs)` | 障碍压制计时。 |
| 9 | :96-104 | 每个切片：`seconds = fround(fround(sliceMs) × fround(0.001))`（:97）→ `stepSubstep`（:100） | `stepSubstep = advancePhysicsSubstep`（generated/driving.js:190）。 |
| 10 | :105-107 | 恢复 live 参数；`updateModeScale(nowMs)` | 缩放动画。 |
| 11 | :110 | `updateChargerExpiry(nowMs)` | `nowMs > chargerExpiryMs` 才到期（driving/booster-state.ts:112-119）。 |
| 12 | :111 | `updateCachedDisplaySpeed()` | **帧末**才更新，所以切片内读到的 `cachedDisplaySpeedKmh` 是上一帧末的值。 |
| 13 | :112 | `updateDualBooster()` | 用本帧速度判 <100 km/h；可能把 state 3 → 10（driving/booster-state.ts:122-155）。 |
| 14 | :113-114 | `updateTeamGauge` / `updateTeamSlotWindow` | 单人 `teamBooster=false` 直接返回（driving/team-gauge.ts:54）。 |
| 15 | :115 | `settleWallCollision(nowMs)` | 结算主气槽撞墙退款（driving/collision-gauges.ts:195-216）。 |
| 16 | :116 | `syncPresentationFields()` | 写 `state.*`，并 `updatePublicGauge()`（driving/collision-gauges.ts:241-267）。 |

bypass 分支（`fullPhysicsBypass` 或 giant frozen，:77-93）整帧不跑切片，只做一次 `updateStateTimerMilliseconds(elapsedMs)`；时间赛正常驾驶不进这个分支。

headless 每帧之后还做两件帧级的事（env/env.mjs:561-573）：`vehicle.updateModeInventory()`（气槽满 → 氮气槽）和 `advanceKartAnimation`（动画槽）。真实游戏里它们在 `updateDriving`（timeattack/driving-loop.ts:151）和 `updateTimeAttackStage`（timeattack/stage-update.ts:130-135）里，每渲染帧一次。

### 1.2 切片级（driving/frame-pipeline.ts:90-204）

| # | 行 | 动作 | 读/写了什么 |
|---|---|---|---|
| 0 | :96-98 | 校验 `0 < seconds ≤ f32(0.002)` | 否则抛错。 |
| 1 | :102 | `full3DRail = motionMode ∈ {2,3}`（入口快照） | 之后进入 rail 下一切片才生效。 |
| 2 | :106 | `updateStateTimer(seconds)` | `Math.round(seconds × 1000)` = 2 ms → `advanceStateTimerMilliseconds`（driving/motion-state.ts:37-59）。**先减计时再算力**。 |
| 3 | :107 | `updateDriftLifecycleTimers(seconds)` | B50、B44 递减；B44 ≤ 0 时 state 2 → 0（driving/drift-gauge.ts:74-87）。 |
| 4 | :108-109 | itemEffects（时间赛为 undefined） | — |
| 5 | :110-111 | `nitroSeamlessRequest && tryConsumeNormalBooster(input)` | 排队的氮气在**切片粒度**立刻消费（driving/vehicle-commands.ts:153-157）。headless 从不排队。 |
| 6 | :112 | `scanSpecialRoad(track)` | MR → HW（driving/special-road.ts:89-92）。 |
| 7 | :113 | `rebuildBodyState(force, torque)` | `force/torque = stagedExternal*`（通常 0）并清零；清 `wheels.surfaceVelocity`；算 `localForwardSpeed / localRightSpeed / localUpSpeed / bodySpeed`（driving/contact-preparation.ts:57-72）。**本切片所有力都读这里算出的局部速度**。 |
| 8 | :114 | `probeWheels(track, full3DRail)` | 4 条射线；`grounded` = 任一轮命中；`contactWorking`；`averageNormal`；`roadDescriptor`；压缩量（driving/wheel-probe.ts:94-188）。 |
| 9 | :115-116 | `motionMode==0 && railContactDescriptor` → `enterRailMode()` | 本赛道无 rail。 |
| 10 | :117 | `applyResetSurfaceRequest()` | 路面 `리셋`。 |
| 11 | :118 | rail 分支 `applyFull3DRail` | 本赛道无。 |
| 12 | :120 | `if (grounded || mrContact || hwContact)` | — |
| 12a | :122-135 | hw 悬停力 | `−10·n · liveForwardAccel · driveScale · 1.5`。 |
| 12b | :136 | `applySuspension(seconds, force, torque)` | 弹簧 + 重力（driving/surface-forces.ts:63-133）。 |
| 12c | :137-138 | `applyLongitudinal(seconds, input, force)` | 驱动/倒车/刹车（driving/continuous-motion.ts:146-238）。 |
| 12d | :139-146 | `delayedDriftRequest` | 落地后补开漂移。 |
| 12e | :147-148 | `applySteeringAndTires(seconds, input, force, torque)` | 转向角、轮胎力、漂移状态机、B50 开窗（driving/steering-tires.ts:88-324）。 |
| 12f | :150 | `applyRoadConsumers(seconds, force)` | BH/MZ/BS/JM/DJ（driving/road-consumers.ts:60-168）。本赛道无。 |
| 12g | :151 | `applyBoosterChargeSurface()` | 路面 `bcharge` 每切片 `committedGauge += 1.6`（driving/contact-preparation.ts:75-80）。 |
| 13 | :152-158 | 腾空：`applyAirState`；清 `activeDrift / oneSubstepDrift / triggerPhase`，`steeringEnvelope = 0` | 腾空没有驱动、没有地面阻力、没有漂移。 |
| 14 | :160 | `updateTachometerIncGauge(full3DRail)` | 判定本切片能否速度充气（driving/contact-preparation.ts:83-95）。 |
| 15 | :161 | `applyDrag(force, torque, full3DRail)` | 用**积分前**的速度（driving/continuous-motion.ts:241-270）。 |
| 16 | :163-164 | `captureRail` / `returnToStandard` | 本赛道无。 |
| 17 | :166-173 | `lteMotion` | 无。 |
| 18 | :174 | `integrateVelocity(seconds, force, torque, integrationExtraForce)` | `v += F/m·dt`；`ω += (τ − gyro)·(12/m)·dt`（driving/continuous-motion.ts:273-309）。 |
| 19 | :175 | `updateInstantAccelerationGauge(seconds)` | X 槽消耗/充能（driving/collision-gauges.ts:92-110）。 |
| 20 | :176 | `accumulateDriftGauge(seconds, full3DRail)` | 漂移集气（driving/drift-gauge.ts:34-58）。 |
| 21 | :177 | `accumulateSpeedGauge(seconds, full3DRail)` | 速度充气（driving/motion-state.ts:62-79）。 |
| 22 | :178 | `updateResetGaugeRefill(seconds, nowMs)` | 撞墙退款分期到账（driving/collision-gauges.ts:152-179）。 |
| 23 | :183 | `linearVelocity += wheels.surfaceVelocity` | 碰撞在“移动路面参考系”里解。 |
| 24 | :184 | `resolvePrimaryCollision(track, input)` | 直接改速度（driving/track-collision.ts:114-202）。 |
| 25 | :185-190 | 自动复位计时 / 静态障碍 / giant | — |
| 26 | :191 | `resolveTrackEvents(track)` | 赛道事件（缩放/重力/特效）。 |
| 27 | :192 | `applySupplementalWheelRecovery(track)` | 1–3 轮命中且补测 4 轮全中 → `v.y += 0.18`（driving/wheel-recovery.ts:85-89）。 |
| 28 | :193 | `applySlipAlignment()` | `slip` 路面一次性速度重定向；**并清 `forwardOneShot`**（driving/slip-alignment.ts:22-44）。 |
| 29 | :194 | `integrateStandardOrientation(seconds)` | **位置积分 `p += v·dt`（用碰撞后的新速度）** + 姿态（driving/orientation-integration.ts:26-30, 50-73）。 |
| 30 | :195 | `updateCollisionGaugeOwners(obstacleCollision)` | 撞墙时开两个 500 ms 观察窗（driving/collision-events.ts:93-97）。 |
| 31 | :196 | `linearVelocity −= wheels.surfaceVelocity` | — |
| 32 | :199-203 | `state.drifting = activeDrift || driftDecay > 0 || oneSubstepDrift`；`driftTime`；非漂移时 `driftDirection = 0` | 观测通道 18/19 的来源。 |

### 1.3 按键边沿在哪里注入

headless 一次决策（env/env.mjs:467-575）：先 `applyAction`（:481-484，此时 `nowMs = T`），再跑 4 个 4 ms 帧（`nowMs = T+4 … T+16`，:502-515）。所以**命令永远在帧与帧之间生效，新状态的第一个切片是 `nowMs = T+4` 那一帧的第一个切片（覆盖模拟时间 [T, T+2]）**。

`applyAction` 的事件顺序（env/action.mjs:69-92）：

1. 松开：Drift → Forward → Reverse → SteerLeft → SteerRight（:70-74）
2. 按下：Forward → Reverse → SteerLeft → SteerRight → Drift（:77-81）
3. 氮气上升沿：`UseItemOrBooster` down+up（:85-88）
4. X 上升沿：`GaugeState` down+up（:89-92）

每个事件经 `DrivingInputAccumulator.dispatch`（input/driving-input.ts:82-97）→ `dispatchOne`（:145-203）→ `handleVehicleDrivingCommand`（driving/vehicle-commands.ts:77-135）。`forward-down` 之后 env 额外做：`startBoosterWindow` 内 `startRaceBooster()`，然后 `startPlayBooster()`（env/action.mjs:101-105）；`forward-up` 在窗口内也 `startRaceBooster()`（:106-108）。

真实游戏顺序相同：`routeBaseDrivingCommand` 先把 forward/reverse/drift 交给物理（timeattack/driving-input-bridge.ts:157-180），再 `routeTimeAttackRaceCommand` 做 startRaceBooster / 氮气 / X（:182-223）。区别是真实游戏的氮气先过 `nitroSeamless.press`（:217-219），见 §6.2。

漂移和弦（input/driving-input.ts:205-215）：任一转向键或漂移键**按下**时，若 `rawDriftHeld && rawSteer != 0 && !driftStartedThisHold` → 发 `drift-start`；任一转向键或漂移键**松开** → 发 `drift-stop`（`vehicle.stopDrift()`）。`driftStartedThisHold` 只在漂移键松开时复位（:184）。

### 1.4 顺序敏感点（两个效果会在同一步都触发）

1. **计时器先减后用**（frame-pipeline.ts:106 在 :138 之前）：每个定时加速的最后 2 ms 被吃掉。3112 → 3110 ms，1400 → 1398 ms，1000 → 998 ms。
2. **B44/B50 在切片开头递减**（:107）：B44 = 0.5 的第 250 个切片开头归零并把 state 2 → 0，所以 state 2 只作用 249 个切片。
3. **排队氮气与计时器同切片**（:106 → :110）：`nitroSeamlessRequest` 会在上一个加速计时归零的**同一个切片**接上氮气，零间隙。headless 做不到。
4. **驱动在轮胎之前**（:138 → :148）：`applyLongitudinalForce` 读到的 `oneSubstepDrift` 是**上一切片**轮胎阶段写的；B50 窗口在轮胎阶段末尾才打开，命令要等下一帧才能看到。
5. **B50 窗口与 forward-down**：命令在帧间处理；窗口在切片末尾打开。16 ms 决策下，漂移键在 T 松开 → 窗口在 [T, T+2] 那个切片末尾打开 → 最早的 forward-down 在 T+16 → 小喷从 [T+16, T+18] 开始。窗口打开到小喷之间有 **14 ms** 的 state 0（见 §5）。
6. **充气资格在切片末判定**（:160 → :177），用的是本切片开头更新过的 `physicsState` 和**上一帧末**的 `cachedDisplaySpeedKmh`。
7. **阻力用积分前的速度**（:161 → :174），是显式项；积分是半隐式（先 v 后 p）。
8. **碰撞在积分之后、位置积分之前**（:174 → :184 → :194）：碰撞冲量会影响本切片的位移。
9. **滑移对齐与位置积分**（:193 → :194）：`forwardOneShot` 在本帧第一个切片被消费；`slip` 路面上的速度重定向发生在位置积分之前。
10. **轮恢复升力在位置积分之前**（:192 → :194）。
11. **帧末才更新显示速度**（frame-update.ts:111）：X 的 ×2 判定、速度充气门槛、动画 `charging` 用的都是上一帧末的速度；`updateDualBooster`（:112）用的是本帧的。
12. **充能器到期在 dual 之前**（:110 → :112）。
13. **命令顺序**（§1.3）：同一决策里 drift-stop → forward-up → forward-down → 氮气 → X。forward-down 先于氮气：若窗口开着，state 已是 2，**同一决策的氮气必失败**；X 在最后，所以“forward-down + X”同一决策是有效组合。
14. **同一决策里 forward-up 先清状态**：`forward-up` 之后同决策的 `startRaceBooster()` 又把 state 1 重新点亮（窗口内）。

---

## 2. 作用在车体上的每一个力 / 力矩 / 速度修改

力累加器 `scratch.force/torque` 每切片从 `stagedExternalForce/Torque`（通常 0）开始（driving/contact-preparation.ts:63-66）。下面的项**相加**，驱动与阻力互不抵消；boost 系数只乘驱动项。

### 2.1 驱动力（driving/continuous-motion.ts:146-202）

```
forwardAxis = body.right × wheels.averageNormal                      (:155；hwContact 且离地时为 specialNormal × −10，:152-153)
             (= body.forward，当车身贴合路面)
if input.forward > 0 && !(raceMotionLocked || pressProtected1C0):    (:157-159)
    driveForce = (liveForwardAccel + giant.forceBonus) × driveScale  (:160-161)   // 2304 × 1
    if physicsState == 1: driveForce = startForwardAccelSpeed        (:163-164)   // 3955.555908203125
    boosterFactor = 1
    if 1 ≤ physicsState ≤ 11:                                        (:166)
        transformAnimation = (physicsState != 2) && animationSlot ∈ {2,4,5,6}     (:167-168)
        boosterFactor = useTransformBooster && transformAnimation
                        ? transAccelFactor : boostAccelFactor       (:169-172)
    if physicsState == 2 && speedRaceMode?.kind != "grip":
        boosterFactor *= driftBoostMulAccelFactor                    (:173-175)
    boosterFactor *= draftAccelerationScale                          (:176)   // 1
    if physicsState == 10: boosterFactor *= dualMulAccelFactor       (:177-179)
    if instantAccelerationActive:
        f = instAccelFactor
        if wallCollGaugeMinVelBound > cachedDisplaySpeedKmh: f *= 2  (:182-184)   // 200 > 上一帧末速度
        boosterFactor *= f                                           (:185)
    if oneSubstepDrift: driveForce = driftEscapeForce                (:187)   // 4916，覆盖 state 1
    force += forwardAxis × driveForce × input.forward × boosterFactor (:189-192)
    if localForwardSpeed < 0:                                        (:193)
        recoverySpeed = (activeDrift || oneSubstepDrift) ? bodySpeed : min(5, bodySpeed)
        force += body.forward × recoverySpeed × massGravityForce    (:196-198)   // 最多 5 × 980 = 4900 N
    reverseAccumulator = 0                                           (:200)
```

- `input.forward` 是 0/1（input/driving-input.ts:168）。**`input.forward = 0` 时没有任何驱动项**，boost 系数也不起作用。
- 状态 2 永远拿不到 `transAccelFactor`（:167 的 `physicsState !== 2`）。
- 倒滑时（`localForwardSpeed < 0`）额外 4900 N 沿 `body.forward`，即 72 m/s² 的“倒转回正”力。

### 2.2 倒车与刹车（driving/continuous-motion.ts:204-237）

```
braking = controlsLocked
if input.reverse > 0 || controlsLocked:                             (:205)
    braking = true
    if forwardSpeed < 0.5:                                          (:207)
        reverseAccumulator += seconds;  if forwardSpeed < −0.5: reverseAccumulator = 1   (:208-209)
        if reverseAccumulator > 0.2 && !controlsLocked:
            force += forwardAxis × (−(backwardAccel) × driveScale × input.reverse)       (:212-215)  // −1825 N
            braking = false
        if braking && ((reverseAccumulator ≤ 0.2 && |rightSpeed| < 0.2) || …):
            linearVelocity = (0,0,0)                                (:219-223)
else if −0.5 ≤ forwardSpeed ≤ 0.5: reverseAccumulator += seconds    (:225-227)
if braking:
    travelDirection = normalize(v) − up·(normalize(v)·up)           (:231-233)
    brakeForce = dot(travelDirection, forwardAxis) > 0.8 ? gripBrake : slipBrake   (:234-235)  // 2070 / 1415
    force −= travelDirection × brakeForce                           (:236-237)
```

- 前进速度 ≥ 0.5 m/s 时按倒车键 = 刹车：沿运动方向 −2070 N（车头对正，夹角 < 36.9°）或 −1415 N（侧滑），**叠加**在阻力之上。
- 同时按前进和倒车：走驱动分支并 `return`（:201），不刹车。

### 2.3 悬挂、重力与坡度（driving/surface-forces.ts:63-133）

```
每轮（命中时）:
    springForce = spring × compression + (compressionDelta / seconds) × damping    (:94-95)
                  damping = compressionDelta > 0 ? 0 : 588
    if springForce > 0:
        verticalForce = dot(wheelNormal, body.up) × springForce                    (:103)
        force += body.up × verticalForce                                            (:105-106)   // 沿 body.up，不是沿路面法线
    torque += cross(wheelOffset, (0,0,verticalForce)) × 0.1                        (:107-119)
force += gravity × mass                                                            (:121-126)   // (0, −58.8, 0) × 100 = −5880 N
```

- `spring = mass × 58.80000305175781 × 0.5 = 2940.000244140625`（driving/physics-parameters.ts:91），静止压缩 0.5 m 时 4 轮合力 5880 N，正好平衡重力。
- 阻尼只有回弹方向（`compressionDelta < 0` 用 588，压缩方向为 0），且 `springForce ≤ 0` 的轮不施力（:98）——悬挂是单边的。
- **坡度效应**：弹簧合力沿 `body.up`，重力竖直向下。车身贴合路面、坡角 θ 时平衡压缩为 5880/cosθ，水平合力 = 5880·tanθ N，方向朝下坡，即
  `a_slope = 58.80000305175781 × tanθ m/s²`（一般形式：`58.8 × body.up 的水平分量`）。
  1° → 1.026 m/s²；3° → 3.082；5° → 5.144；10° → 10.368 m/s²。**这是 6 倍重力**，上坡 3° 就吃掉 308 N（正常驱动的 13 %）。这一条是解析推导，没有跑赛道验证车身贴合假设（**不确定**：若车身与路面法线长期不重合，数值会偏）。
- 腾空（driving/surface-forces.ts:136-158）：`force += gravity × mass / gravityDivisor`；`torque −= 30·ω`；`freeOrientationLatch` 或 `motionMode == 6` 时加回正力矩。

### 2.4 轮胎（driving/steering-tires.ts:88-324）

转向角（:101-111）：

```
maxSteerRadians = π × 10 / 180 = 0.17453292
steeringAngle = steer × maxSteerRadians × exp(−|forwardSpeed / 25.468 × steeringExponentialScale × catchupSteeringScale|)
if input.forward != 0 && steeringEnvelope × steeringAngle > 0 && |steeringEnvelope| < |steeringAngle|:
    steeringAngle = steeringEnvelope          // 同向时转角不能超过上一拍
else:
    steeringEnvelope = steeringAngle          // 松油门（forward == 0）或换向时，包络立即跟上
```

`steer = rawSteer × (steeringInverted ? −1 : 1)`（:100），`rawSteer ∈ {1, 0, −1}`；左右同时按 = −1（右键后按，input/driving-input.ts:158-161）。

轮胎力（:303-316）：

```
totalGrip = frontGrip + rearGrip
yawTorque = 0.5·frontGrip − 0.5·rearGrip
cornerDrag = ordinaryTurn ? −|totalGrip| × cornerDrawFactor : 0            (:305-306)
force += body.right × totalGrip + (−body.forward) × cornerDrag              (:309-313)
torque.y += yawTorque ;  torque.z −= leanTorque                            (:315-316)
```

**注意符号**：`cornerDrag < 0`，乘以 `−body.forward` 后是**沿 +body.forward 的推力** `0.253 × |totalGrip|`，不是阻力。普通转向时轮胎力方向 = `right + 0.253·forward`；漂移分支（:177-245）`cornerDrag = 0`，轮胎力纯沿 `body.right`。

各分支的 `frontGrip / rearGrip`（`m·g = 980`，`lateralRatio = localRightSpeed / groundSpeed`，`frontYaw = rearYaw = ω_y × 0.5 / groundSpeed`，`direction = sign(forwardSpeed)`）：

| 分支 | 行 | frontGrip | rearGrip |
|---|---|---|---|
| 触发阶段 `triggerPhase` | :149-155 | 0 | `−980 × 5 × (steer × maxSteerRadians) × 0.2` = ∓29.9 N |
| 漂移（普通路面，`activeDrift`） | :218-227 | `980 × (steer·maxSteer × direction − lateralRatio − frontYaw)` | `980 × (−lateralRatio + rearYaw)` |
| 漂移衰减 / oneSubstepDrift / roadTransient | :228-235 | `980 × (steeringAngle × direction − lateralRatio − frontYaw)` | `980 × (−lateralRatio + rearYaw)` |
| 普通转向 `ordinaryTurn` | :266-271 | `4900 × (steeringAngle × direction − lateralRatio − frontYaw)` | `4900 × (−lateralRatio + rearYaw)` |
| `groundSpeed ≤ 5` | :281-301 | `4900 × (nearStopAngle − lateralRatio − frontYaw)` | `4900 × (−lateralRatio + rearYaw)` |

漂移分支的抓地系数是普通转向的 1/5（`driftSlipFactor = 0.2`），且没有 cornerDraw 推力。`leanTorque = −(frontGrip + rearGrip) × driftLeanFactor`（漂移，:236）或 `× steerLeanFactor`（普通，:272）。

### 2.5 阻力（driving/continuous-motion.ts:241-270）

```
force −= airFriction × v                         // −3·v                      (:250-251)
torque −= airFriction × ω                        // −3·ω                      (:252-253)
if full3DRail || wheels.grounded:
    roadFactor = 1  (路面标签 "DFx.y" 时为 x + 0.1·y)                         (:255-260)
    force −= |v| × v × liveDragFactor × dragScale × catchupDragScale × roadFactor   // |v|·v·0.663   (:261-266)
```

平路、无坡度、无转向时 `2304 = 3v + 0.663v²` → `v = 56.731 m/s = 204.23 km/h`。

| 速度 | 阻力 N | 减速度 m/s² |
|---|---|---|
| 100 km/h | 594.9 | 5.95 |
| 150 km/h | 1276.0 | 12.76 |
| 200 km/h | 2213.0 | 22.13 |
| 250 km/h | 3405.7 | 34.06 |
| 300 km/h | 4854.2 | 48.54 |

腾空时只有 `−3v`，没有地面阻力，也没有驱动。

### 2.6 路面 consumer / 特殊路面 / rail（village_R01 都没有）

- `BH` 牵引：每切片直接 `v += (offset/|offset|²) × strength × 25`（driving/road-consumers.ts:64-89）。
- `MZ`：直接覆盖 `linearVelocity`，并 `setRoadActionState(16, 3000)`（:90-106）。
- `BS`：**覆盖整个 force**，并 `setRoadActionState(13, 1000)`（:107-132）。
- `JM` / `DJ`：一次性改速度 + `roadCooldown = 0.3 s` + state 14 / 15 + `requestMotionMode(false, 6)`（:134-167）。
- `bcharge`：每切片 `committedGauge = min(3860, committedGauge + 1.6)`（driving/contact-preparation.ts:75-80），即 +800/s。
- `점프`：`liveForwardAccel = 6000`、`liveDragFactor = 0.5`（driving/contact-preparation.ts:98-102）。
- MR / HW：改 `body.up/forward/right` 与重力方向（driving/special-road.ts:95-174）。
- rail：`applyVehicleRailDynamics`（driving/rail-dynamics.ts:102-217）用 `config.accelFactor × liveForwardAccel × boostFactor` 沿轨道方向驱动，速度被夹在 `[minVelocity, maxVelocity]`。

### 2.7 积分（driving/continuous-motion.ts:273-309；driving/orientation-integration.ts:26-30）

- 线性：`v += (F_total / mass) × seconds`，逐轴 f32（:279-281）。`F_total` 含 `integrationExtraForce`（:276）。任一分量非有限数则清零速度（:277）。
- 角：`inverseInertia = 12 / mass = 0.12`（:282）；`ω += (τ − ω × (I⁻¹ω)) × I⁻¹ × seconds`（:287-308）。
- 位置：`p += v × seconds`（orientation-integration.ts:27-29），用的是**本切片积分后、碰撞修正后**的速度 → **半隐式（辛）欧拉，dt = 切片秒数**。
- 姿态：四元数显式欧拉 + 归一化（driving/orientation-math.ts:165-193）；翻车保护最多重试 5 次（driving/orientation-integration.ts:59-72）。

### 2.8 不经过力、直接改速度的地方

| 位置 | 效果 |
|---|---|
| driving/continuous-motion.ts:221 | 倒车键在近静止时 `linearVelocity = 0` |
| driving/road-consumers.ts:88, 100-104, 152, 163 | BH / MZ / JM / DJ |
| driving/track-collision.ts:146 | 高位接触：`v = lateral − incoming × 0.7·|forward·n|` |
| driving/track-collision.ts:169-195 | 墙面（lowHit）：`v += −1.5·incoming − slideDir × min(1.5·impact, 0.6·slideSpeed)`，`recoil.y = 0`；`|v|² < 100 && !activeDrift && grounded && forward == 1 && rawSteer = ±1` 时再加转向辅助冲量与 `ω_y += (6·turnAmplifier + 2)·steer`（:172-194） |
| driving/track-collision.ts:239, 263 | 障碍物版本 |
| driving/track-collision.ts:289-301, 304-316 | 高位接触 / 撞墙、障碍的角速度冲量（上限 50） |
| driving/wheel-recovery.ts:85-89 | 1–3 轮命中、补测 4 轮全中：`v.y += 0.18000000715255737`（每切片） |
| driving/slip-alignment.ts:36-41 | `slip` 路面 + `forwardOneShot` + `B44 > 0`：`v = 0.5·v + 0.5·|v|·tangent` |
| driving/vehicle-commands.ts:585-588 | 事件重力：`v /= 4`，`ω /= 5` |
| driving/automatic-reset.ts:93-98 | hard press：线速度、角速度清零 |
| driving/frame-pipeline.ts:183, 196 | 进出“移动路面参考系” |

### 2.9 驱动力数值表（平路、无坡度）

| 情形 | 驱动 N | 加速度 m/s² | 极速 km/h |
|---|---|---|---|
| state 0（grip） | 2304.00 | 23.040 | 204.23 |
| state 1 起步 ×1.534 | 6067.82 | 60.678 | 336.35 |
| state 1 起步 ×1.8597 | 7356.31 | 73.563 | 371.15 |
| state 2 小喷（1.534 × 1.42） | 5018.76 | 50.188 | 305.18 |
| state 3 氮气，槽 0/1/3 | 3534.34 | 35.343 | 254.83 |
| state 3 氮气，槽 2/4/5/6 | 4284.84 | 42.848 | 281.38 |
| state 10 dual，槽 2/4/5/6 | 4584.78 | 45.848 | 291.33 |
| 小喷 + X | 5972.32 | 59.723 | 333.63 |
| 小喷 + X（< 200 km/h） | 11944.64 | 119.446 | — |
| dual + X | 5455.89 | 54.559 | 318.53 |
| dual + X（< 200 km/h） | 10911.78 | 109.118 | — |
| 侧滑（oneSubstepDrift）state 0 | 4916.00 | 49.160 | 301.96 |
| 侧滑 + 小喷 | 10708.42 | 107.084 | — |
| 侧滑 + 小喷 + X（< 200 km/h） | 25486.05 | 254.860 | — |

一维积分（只有驱动 + 阻力，平路）的参考值：起步加速 1.398 s 后 66.79 m/s（240.5 km/h），0.58 s 过 120 km/h；60 m/s 起氮气 3.110 s → 77.42 m/s（278.7 km/h）；70 m/s 起 dual 2.174 s → 79.87 m/s（287.5 km/h）；50 m/s 起小喷 0.498 s → 63.34 m/s（228.0 km/h），同样时间 grip 只有 52.09 m/s。

grip 从 278.7 km/h 衰减：0.5 s 后 251.9，1 s 后 235.3，2 s 后 217.9，4 s 后 207.0，8 s 后 204.4 km/h。所以“grip 极速 219 / 247 km/h”与平路公式不矛盾：那是加速结束后 0.5–2 s 内的残余速度。

---

## 3. 加速状态机

### 3.1 状态总表（时间赛单人只会出现 0 / 1 / 2 / 3 / 10）

| state | 进入 | 退出 | 驱动 = 基数 × 系数 | 备注 |
|---|---|---|---|---|
| 0 | 默认 | — | 2304 × 1 | 唯一能速度充气的状态 |
| 1 起步 | `startVehicleRaceBooster`：仅当 `physicsState == 0`（driving/vehicle-commands.ts:394-403），`stateRemainingMs = 1400` | 计时（**1398 ms**）；`forward-up` | 3955.555908203125 × 1.534 或 1.8597 | 窗口：真实游戏 `startAtMs ± 100 ms`（timeattack/lifecycle.ts:172-177）；headless `nowMs ∈ [0, 100]`（env/env.mjs:476-478） |
| 2 小喷 | `startDriftInstantBoost`（driving/vehicle-commands.ts:138-146）；或 dirt/slip 路面触发（driving/steering-tires.ts:134-144，本赛道无） | `B44 ≤ 0`（**498 ms**）；`forward-up` | 2304 × 1.534 × 1.42 | `stateRemainingMs = 0`，不走状态计时；不受动画槽影响 |
| 3 氮气 | `startVehicleNormalBooster`（driving/booster-state.ts:64-90） | 计时（**3110 ms**）；`forward-up`；936 ms 后自动 → 10 | 2304 × 1.8597 或 1.534 | 入口条件见 §3.3 |
| 4 组队 | 队内槽 14 | — | 同 3 | 单人不出现 |
| 10 dual | `updateVehicleDualBooster`（driving/booster-state.ts:147-153） | 计时（与 3 同一个计时）；`forward-up`；速度 < 100 km/h → 3 并锁死 | 2304 × (1.8597 或 1.534) × 1.07 | `dualBoosterTeam` 单人恒 false |
| 13–16 路面动作 | `beginRoadAction`（driving/motion-state.ts:24-34） | 计时 | 落在 [1,11] 之外 → 系数 1 | `forward-up` **不清**；本赛道无 |
| 18 表演 | `startPlayBooster`：`raceMotionLocked && rawDriftHeld`（driving/vehicle-commands.ts:409-415），1000 ms | 计时（998 ms）；`forward-up` | 2304 × 1 | 倒计时阶段才有；headless `raceMotionLocked=false`（env/world.mjs:153） |

`advanceStateTimerMilliseconds`（driving/motion-state.ts:44-59）：`stateRemainingMs ≤ 0` 时除 0 和 2 以外一律回 0；否则减 `ms`，减到 0 即回 0。state 2 只由 B44 管。

### 3.2 计时器的精确切片数

`seconds = 0.0020000000949949026`（f32），`Math.round(seconds × 1000) = 2`（driving/motion-state.ts:41）。

| 计时 | 设定 | 生效切片 | 生效时长 |
|---|---|---|---|
| 氮气 `normalBoosterTime` | 3112 ms | 1555（切片 1556 开头归零） | 3110 ms |
| 起步 `startBoosterTimeSpeed` | 1400 ms | 699 | 1398 ms |
| 小喷 `B44 = driftBoostTick / 1000` | 0.5 s | 249（切片 250 开头归零） | 498 ms |
| 小喷窗口 `B50` | 0.5 s | 249 | 498 ms |
| 表演 | 1000 ms | 499 | 998 ms |

### 3.3 每个按键边沿在每个状态做什么

`handleVehicleDrivingCommand`（driving/vehicle-commands.ts:77-135）：

| 边沿 | 行 | 行为 |
|---|---|---|
| `drift-start` | :84-93 | `grip` 模式直接返回。**`driftDecay ≤ 0` 才生效**：`activeDrift = true; triggerPhase = true; driftTailLatch = localForwardSpeed > 0`；离地时 `delayedDriftRequest = true`。`state.driftDirection` 无论如何都写。 |
| `drift-stop` | :94-98 | `stopDrift()`：`activeDrift = false; delayedDriftRequest = false`（+ dirt 路面的 `roadTransient`；driving/vehicle-commands.ts:494-504）。**不清** `triggerPhase`、`driftDecay`。 |
| `use-item-or-booster` | :99-103 | 非道具赛：`startNormalBooster(input)` 然后 `armDualBooster()`。 |
| `instant-acceleration` | :108-111 | `instAccelGaugeLength > 0 && instantGauge ≥ 400` → `instantAccelerationActive = true`（电平标志，不是 one-shot；气槽耗到 0 才结束）。 |
| `forward-down` | :112-121 | `forwardOneShot = true`；若 `B50 > 0` → `startDriftInstantBoost`（**不检查当前状态**）；否则道具赛逃生。 |
| `forward-up` | :122-128 | `physicsState ∉ [13,16]` → `physicsState = 0; stateRemainingMs = 0; boostTime = 0`。**不清** `instantAccelerationActive`、B50、B44、`dualActiveSpeedLocked`。 |

`startVehicleNormalBooster`（driving/booster-state.ts:64-90）入口条件，缺一即**静默失败**（不消耗槽）：

1. 非道具赛（:66）；
2. `physicsState == 0 || physicsState == 18`（:67）；
3. **`input.forward > 0`**（:67）——即按下那一刻油门必须是按住的；
4. `speedSlots[0] == 6` 且未 disabled（:68-71）。

成功：槽队列 shift + push(−1)（:72-75），`physicsState = 3`，`dualActiveSpeedLocked = false`，`stateRemainingMs = 3112`，`resultBoosterCount++`，`chargerBoosterUses++`，充能器计数（:76-88）。

`startDriftInstantBoost`（driving/vehicle-commands.ts:138-146）：`B50 = 0; B44 = 0.5; physicsState = 2; stateRemainingMs = 0`。所以**在 state 2 期间再次 forward-down（只要有新窗口）会把 498 ms 重新计满**。

由此得到的按键语义表：

| 当前 state | forward-up | forward-down | 氮气按下 | X 按下 |
|---|---|---|---|---|
| 0 | 无 | `forwardOneShot`；B50 > 0 → 2 | → 3（需油门按住且有槽） | 置标志 |
| 1 | → 0（窗口内又 → 1） | B50 > 0 → 2（**丢掉起步计时**） | 失败 | 置标志（×1.19/×2.38 叠在 1 上） |
| 2 | → 0（B44 继续走） | B50 > 0 → B44 重置 0.5，仍是 2 | 失败 | 置标志（叠在 2 上） |
| 3 | → 0（丢掉剩余计时） | B50 > 0 → 2 | 失败 | 置标志 |
| 10 | → 0（丢掉剩余 2174 ms） | B50 > 0 → 2 | 失败 | 置标志（叠在 10 上） |
| 18 | → 0 | — | → 3 | 置标志 |

### 3.4 动画槽（`runtime.animationSlot`）与加速系数

物理只在一处读它（driving/continuous-motion.ts:166-172；rail 版在 driving/rail-dynamics.ts:141-145）：

```
transformAnimation = (physicsState != 2) && animationSlot ∈ {2, 4, 5, 6}
boosterFactor = useTransformBooster && transformAnimation ? 1.8597400188446045 : 1.5339999198913574
```

槽由 kart 动画控制器每帧写入（`setAnimationSlot`，driving/vehicle-commands.ts:593-596；真实游戏在 timeattack/stage-update.ts:130-135）。headless 用 `KartAnimationSlotMachine` 复刻（env/kart-animation.mjs:29-104）：

- `charging = (displaySpeedKmh > 120) || (physicsState > 2 && physicsState < 12)`（:85-88）；
- `dualMode ∈ {1,2}` 且 `charging` 且槽 == 2 → 进 4，持续 700 ms（:58-59）；
- 否则 `physicsState != 10` 且槽 ∈ {4,5} → 进 6（:60-61）；
- `charging` 且槽 ∈ {0,3} → 进 1，持续 700 ms；`!charging` 且槽 ∈ {1,2} → 进 3（:63-66）；
- 片段到时后 1→2、6→2、3→0、4→5；片段长 666 ms（槽 2、5 无后继）（:33, :72-82）。

**变换槽 = {2,4,5,6}；非变换槽 = {0,1,3}。** 氮气从槽 2 起步的完整时间线（speed > 120 km/h 持续）：[0, 624) 槽 2 → [624, 1324) 槽 4 → [1324, 1990) 槽 5 → [1990, 2656) 槽 6 → [2656, 3110] 槽 2，全程 1.8597。从槽 0 或 3 起步：[0, 700) 槽 1（**1.534**）→ 槽 2 → 4 → 5 → 6。从槽 1 起步：等到当前 700 ms 片段结束才到槽 2。

损失量：700 ms × (4284.84 − 3534.34) N / 100 = **5.25 m/s 的冲量**。槽是策略观测里没有的隐藏状态（env/observation.mjs 的 88 维没有它）。

### 3.5 dual 的精确时序

参数：`duration = 3112`，`tick = f32(3112 / 100) = 31.1200008392334`，`minimum = trunc(tick × 20) = 622`，`maximum = trunc(tick × 30) = 933`（driving/booster-state.ts:183-187）。

每帧末（driving/booster-state.ts:122-155）：

```
if physicsState == 10:
    if dualTransLowSpeed (100) > cachedDisplaySpeedKmh:      // 本帧速度
        physicsState = 3 (或 4); dualBoosterState = 4; dualBoosterMode = 0; dualActiveSpeedLocked = true
    else: dualBoosterMode = 3
    return
remaining = refreshDualBoosterReady()                        // 见下
if remaining !== undefined:
    if dualBoostAutoArm: dualBoosterState = 6
    if dualBoosterState == 6 && remaining <= 0:
        physicsState = 10; dualBoosterState = 5; dualBoosterMode = 3; dualReadyRemainingMs = 0
```

`refreshDualBoosterReady`（:163-197）：`dualActiveSpeedLocked` 且 state 3/4 → 锁定返回；state 不是 3/4 → 清零；否则 `elapsed = duration − stateRemainingMs`，`classifyDualBoosterReady(elapsed, 622, 933)`（:199-210）：

- `elapsed > 983` → 3（错过）；
- `elapsed < 622` → 2（太早）；
- `速度 < 100 km/h` → 4；
- `dualBoosterState == 6` → 6；
- 否则 `dualBoostAuto ? 7 : 8`。

`dualBoostAuto` / `dualBoostAutoArm` 默认 true（generated/driving.js:64-65）；真实游戏用选项覆盖（app/race-configuration.ts:52 → driving/vehicle-commands.ts:27-30；1587 时 `dualBoostAutoArm = enabled`）。

headless 4 ms 帧：`elapsed = 4n` ms。

- n = 156（624 ms）：`dualBoosterMode = 1`，`dualReadyRemainingMs = 309`（动画槽 2 → 4）；
- n = 234（**936 ms**）：`remaining = max(0, 933 − 936) = 0` → **state 10**；
- state 10 的第一个切片在 936 ms；持续到计时结束（3110 ms）→ **2174 ms**。

真实浏览器里 `updateDualBooster` 每渲染帧一次，`elapsed ≥ 933` 的第一帧末触发（60 Hz 约 933.3 ms）。手动模式（选项关）下 `armDualBooster`（:157-160）在按下时 `elapsed = 0` 拿不到就绪，**必须在 622–933 ms 窗口内再按一次氮气键**才会 arm。

### 3.6 漂移相关标志与计时

| 标志 | 置位 | 清零 | 作用 |
|---|---|---|---|
| `activeDrift` | `drift-start` 且 `driftDecay ≤ 0`（driving/vehicle-commands.ts:87） | `drift-stop`（:502）；`groundSpeed ≤ 5`（driving/steering-tires.ts:286）；腾空（driving/frame-pipeline.ts:154） | 漂移分支；`driftDecay` 期间禁止再开 |
| `triggerPhase` | 同上（:88） | `triggerTimer ≤ 0`（driving/steering-tires.ts:156-167） | 触发阶段：前轮抓地 0 |
| `triggerTimer` | 第一个触发切片设为 `driftTrigTime = 0.2`（:169） | 每切片减 `seconds` | 切片 1 设定，切片 2–101 递减，切片 101 归零 → `triggerPhase = false` 并开 `driftGaugeWindow`（`driftGaugeElapsed = 0, pendingGauge = 0`） |
| `driftDecay` | 第一个触发切片设为 `triggerTimer × 2 = 0.4`（:170） | 只在漂移分支里减（:245） | **触发阶段不减**。所以 `drift-start` 命令到下一次被接受要 301 切片 = **602 ms**（202 ms 触发 + 400 ms 衰减） |
| `oneSubstepDrift` | `!activeDrift && !triggerPhase && |localRightSpeed| > 1.2·|localForwardSpeed| && groundSpeed > 15`（driving/steering-tires.ts:145-147） | 每个轮胎切片开头（:122）；腾空（driving/frame-pipeline.ts:155） | 下一切片驱动基数换成 4916 N（driving/continuous-motion.ts:187）；本切片走漂移轮胎分支（无 cornerDraw、20 % 抓地）；`state.drifting` |
| `driftTailLatch` | `drift-start` 时 `localForwardSpeed > 0`（driving/vehicle-commands.ts:89） | 只有 `groundSpeed ≤ 5`（driving/steering-tires.ts:290） | B50 开窗的必要条件。**一次漂移之后整场比赛都保持 true** |
| `driftGaugeWindow` | 触发阶段结束（:162-166） | `commitDriftGauge()`：普通转向分支（:279）或低速分支（:292） | 漂移集气；期间禁止速度充气（driving/contact-preparation.ts:93） |
| `B50` | 见下 | 每切片减（driving/drift-gauge.ts:76-79）；forward-down 消费（driving/vehicle-commands.ts:140） | 0.5 s 小喷触发窗 |
| `B44` | `startDriftInstantBoost`（:141-142） | 每切片减，≤ 0 时 state 2 → 0（driving/drift-gauge.ts:80-86） | 小喷时长 |
| `delayedDriftRequest` | 离地时 `drift-start`（driving/vehicle-commands.ts:90） | 落地切片处理（driving/frame-pipeline.ts:139-146） | — |

**B50 开窗条件**（driving/steering-tires.ts:319-323，在每个轮胎切片末尾）：

```
driftingAtEntry = activeDrift || oneSubstepDrift(入口值)        (:120-121)
if driftTailLatch && driftingAtEntry && !activeDrift && !oneSubstepDrift(出口值) && B50 == 0:
    driftTailLatch = forwardSpeed > 0 ;  B50 = 0.5
```

两条路：

1. **漂移键松开**：`activeDrift` 由 true 变 false 的第一个切片。若此刻侧滑角 < 50.19°（atan 1.2），窗口立刻开；若侧滑角仍 > 50.19°，`oneSubstepDrift` 变 true，窗口要等侧滑角**回落到 50.19° 以下**才开。
2. **不需要漂移键**：`oneSubstepDrift` 由 true 变 false（侧滑角向下穿过 50.19°，车速 > 54 km/h）且 `B50 == 0` → 开窗。`driftTailLatch` 一次漂移后常真，所以整场任何一次“侧滑角从 > 50.19° 掉到 < 50.19°”都会开一个新窗，**包括小喷正在跑的时候**。

---

## 4. 气量

### 4.1 速度充气

资格（driving/contact-preparation.ts:83-95，每切片）：`chargeBoostBySpeed ≠ 0`、`max(driftMaxGauge,1) ≠ 1`、`(full3DRail || contactWorking)`、`physicsState == 0`、`!driftGaugeWindow`、`cachedDisplaySpeedKmh ≥ 120`（上一帧末的速度）。

累积（driving/motion-state.ts:62-79）：`driftGaugeElapsed += seconds`；速率 `350`，充能器激活时 `700`；`gain = seconds × rate`（rail ×2）；`committedGauge = min(3860, committedGauge + gain)`。

### 4.2 漂移集气（driving/drift-gauge.ts:34-58）

条件：非道具/非 grip、落地（或 rail）、`driftGaugeWindow`、`localForwardSpeed ≥ 0`。

```
charge = localRightSpeed² × seconds                         (rail ×2)
driftGaugeElapsed += seconds
weighted = driftGaugeElapsed < 0.2 ? 3·charge
         : driftGaugeElapsed < 0.5 ? 1.5·charge
         : charge / (2·driftGaugeElapsed)
if 充能器激活: weighted *= driftGaugeFactor (2)
pendingGauge += weighted
```

匀速侧滑 v_r 持续 T ≥ 0.5 s 的总量：`pending = v_r² × (1.05 + 0.5·ln(2T))`（充能器 ×2）。

| v_r | T = 2 s | T = 4 s |
|---|---|---|
| 20 m/s | 697（18 %） | 836（22 %） |
| 30 m/s | 1568（41 %） | 1882（49 %） |
| 40 m/s | 2789（72 %） | 3345（87 %） |

**漂移集气不看 `physicsState`**：氮气/dual/小喷期间照样集气，充能器窗口内还 ×2。

提交 `commitDriftCharge`（:61-71）：`committedGauge = min(3860, committed + pending)`；关窗；`driftGaugeElapsed = 0`；`pendingGauge = 0`。提交发生在 `driftDecay` 归零后的第一个普通转向切片。

### 4.3 气槽 → 氮气槽

`updateVehicleModeInventory`（driving/vehicle-commands.ts:433-445）：`committedGauge === 3860`（严格相等）→ 减 3860，第一个空槽写 6；**没有空槽就白丢**。headless 每 4 ms 帧调一次（env/env.mjs:561）。

### 4.4 X（瞬间加速）气槽（driving/collision-gauges.ts:92-110）

- 激活中：`instantGauge −= 1000 × seconds`，降到 0 关标志，期间不充能。
- 未激活且 `cachedDisplaySpeedKmh ≥ 120`：`rate = physicsState == 0 ? 0.07 : 0.02`，非 0 状态且充能器激活再 `+0.03`；`charge = rate × seconds × 2000` → **140 / 40 / 100 每秒**；上限 2000。

### 4.5 充能器（driving/booster-state.ts:93-119）

- 每次成功用氮气：`chargerBoosterUses++`；`chargerEnabled && !chargerActive` 时 `chargerPendingUses++`（:85-86）。
- 激活条件：`trunc(chargerBoosterUses / 5) > chargerActivations`、`chargerExpiryMs ≤ currentUpdateMs`、`!chargerActive`、`chargerPendingUses == 5`（:96-99）。
- 激活：`chargerActive = true`，`chargerPendingUses = 0`，`chargerExpiryMs = currentUpdateMs + trunc(3750 × chargerDurationScale)`（:100-104）。
- 到期：`nowMs > chargerExpiryMs` 才清（:112-119），并把 `chargerPendingUses` 清 0。

效果：速度充气 700/s、漂移集气 ×2、X 充能 +60/s、撞墙 X 补偿 0.24（vs 0.15）。**漂移中撞墙 pending ×100 的那条（driving/drift-gauge.ts:102-104）在本 headless 配置里不生效**，见 §6.2。

### 4.6 撞墙补偿

- 主气槽退款（driving/collision-gauges.ts:182-226）：撞墙帧速度 ≥ 200 km/h 才开窗（driving/tachometer.ts:137-148）；500 ms 后 `loss = 撞前帧末速度 − 当前`；`loss ≥ 200` → 退 1.01 格；`loss < 50` → 无；否则 `(loss − 50)/150`；随后 500 ms 内按 `initial × seconds × 2` 分期到账。
- X 气槽（:113-149）：撞墙时速度 ≥ 0 即可开窗，冷却 3000 ms；500 ms 后掉速 ≥ 50 km/h → `+0.15 × 2000 = 300`（充能器 +180）。

---

## 5. “早 16 ms 比晚 16 ms 更值钱”的所有位置

| # | 位置 | 机制 | 每 16 ms 的代价 |
|---|---|---|---|
| 1 | 起步窗口（headless `nowMs ∈ [0,100]`，env/env.mjs:476-478；真实 `startAtMs ± 100`，timeattack/lifecycle.ts:172-177） | 窗口内**每次** forward-down / forward-up 边沿都会（重新）点亮 state 1（env/action.mjs:101-108；driving/vehicle-commands.ts:394-403） | 把 1400 ms 计时重置。最晚一次重置在 `nowMs = 96`：state 1 持续到 ≈ 1494 ms（多 96 ms 的 6068 N）。一维估算：1.494 s 时 248.5 km/h vs 237.6 km/h（+3.0 m/s），约 +0.04–0.05 s。 |
| 2 | B50 窗口内的 forward-down（driving/vehicle-commands.ts:112-121） | 窗口只开 498 ms；小喷固定 498 ms，晚按 = 整段后移 | 16 ms × (5018.76 − 2304)/100 = **0.434 m/s** 冲量；按阻力时间常数 1/(0.03 + 2·0.00663·v)（60 m/s 时 1.21 s）≈ 0.5 m。 |
| 3 | X 叠在小喷/dual 上（driving/continuous-motion.ts:180-186） | X 是电平标志，只在 `input.forward > 0` 时乘进系数 | 叠小喷 16 ms × (5972.32 − 5018.76)/100 = 0.153 m/s；叠 dual 0.139 m/s。X 激活后松油门 = 纯浪费（气槽照扣，driving/collision-gauges.ts:96-101）。 |
| 4 | 氮气按下（driving/booster-state.ts:67） | 必须 state ∈ {0,18} 且 `input.forward > 0`。失败不消耗槽，但这次按键作废 | 16 ms × (4284.84 − 2304)/100 = **0.317 m/s**。两个坑：油门松着按必失败；同一决策里 forward-down 触发了小喷（state 已是 2）再按必失败（env/action.mjs:77-88 的顺序）。 |
| 5 | 加速结束后的第一拍 | 小喷在 [T, T+498] 结束，下一拍是 T+512；氮气在 [T, T+3110] 结束，下一拍是 T+3120 | 小喷→氮气之间固定 14 ms 的 state 0；氮气→氮气之间 10 ms。 |
| 6 | `drift-start`（driving/vehicle-commands.ts:86；driving/steering-tires.ts:156-172, 245） | `driftDecay > 0` 时整条命令被忽略（602 ms 锁定期）；而且和弦锁存 `driftStartedThisHold` 仍为 true，**在漂移键松开之前不会再触发**（input/driving-input.ts:205-211） | 早按一次 = 这次长按整段作废。 |
| 7 | 松油门重置转向包络（driving/steering-tires.ts:107-111） | `input.forward == 0` 的那一个切片，转角立刻给到 `steer × maxSteer × exp(−v/25.468)` | 弯前松一拍 = 下一拍满转角。 |
| 8 | 气槽满（driving/vehicle-commands.ts:437） | `committedGauge` 到 3860 后继续充气被 clamp 掉；只有 state 0 能充 | 气槽一满就该用掉一槽，否则白充。 |
| 9 | 动画槽（driving/continuous-motion.ts:166-172） | 槽 2 起步的氮气全程 1.8597；槽 0/1/3 起步前 700 ms 只有 1.534 | 5.25 m/s 冲量（不是按键时机，但与“速度刚回到 120 km/h 以上多久”有关）。 |
| 10 | 撞墙补偿窗（driving/collision-gauges.ts:113-226） | 500 ms 观察窗内掉速 ≥ 50 km/h 才有补偿 | 与按键无关。 |

小喷触发链在 16 ms 决策下的固定延迟：漂移键在 T 松开 → 窗口在 [T, T+2] 末尾打开 → 油门最早在 T 松（同一决策）→ T+16 按下 → 小喷从 [T+16, T+18] 开始。相对“窗口一开就触发”的理想情况，每次小喷少 14 ms 的 2.18× 和 16 ms 的无驱动（一维：50 m/s 时约 −0.38 −0.29 = −0.67 m/s）。决策间隔 8 ms 时 14 ms 的空档缩到 6 ms。

---

## 6. 可利用的怪癖（只靠按键）与 headless / 真实循环差异

### 6.1 怪癖

1. **不需要漂移键的小喷窗**（driving/steering-tires.ts:145-147, 319-323）：一次漂移之后 `driftTailLatch` 常真，任何一次侧滑角向下穿过 50.19°（车速 > 54 km/h）都会开 0.5 s 窗口；窗口可以在小喷进行中打开，forward-down 会把 B44 重置为 0.5（driving/vehicle-commands.ts:138-146）。只要能让侧滑角每 < 0.5 s 向下穿过一次阈值，就能把 state 2（5018.76 N，50.2 m/s²，比氮气 4284.84 N 和 dual 4584.78 N 都大）几乎连续地续下去，每次续接只付 16 ms 的无驱动（forward-up 到 forward-down 之间）。
2. **侧滑中的 4916 N**（driving/continuous-motion.ts:187）：`oneSubstepDrift` 为真时驱动基数是 4916 N 而不是 2304 N，叠上小喷是 10708.42 N（107 m/s²），再叠 X（< 200 km/h）25486.05 N。方向是 `body.forward`，与速度夹角 > 50°，所以沿速度的分量要打 cos 折扣。
3. **起步加速可续**（§5 第 1 条）。
4. **X 叠乘**：X 与小喷 / dual / 起步都相乘；最划算的是在同一决策里“forward-down 触发小喷 + X”（env/action.mjs:77-92 的顺序保证 X 在后）。
5. **松油门 = 满转角**（driving/steering-tires.ts:107-111）。
6. **松油门砍掉剩余 dual 换小喷**：forward-up 清 state 10（driving/vehicle-commands.ts:122-128），再 forward-down 拿 498 ms 的 2.18×。气多时是合理用法。
7. **转向键松开 = 漂移结束**（input/driving-input.ts:213-214）：按住漂移键时松开任一转向键会 `drift-stop`；换向必须先松开漂移键再按，否则 `driftStartedThisHold` 挡住重新开始。
8. **倒滑回正力**（driving/continuous-motion.ts:193-199）：`localForwardSpeed < 0` 时按油门额外 4900 N。
9. **充能器窗口内漂移 ×2**（driving/drift-gauge.ts:55-56）：漂移集气不看 `physicsState`，所以第 5 槽氮气**跑的同时**漂移也按 ×2 集气。
10. **腾空**：没有地面阻力（只有 −3v）也没有驱动（driving/frame-pipeline.ts:152-158；driving/continuous-motion.ts:254）。grip 状态下速度 > 204 km/h 时腾空比贴地更省速度；加速状态下腾空则完全浪费。
11. **普通转向有前推力**（driving/steering-tires.ts:305-313）：`0.253 × |totalGrip|` 沿 +forward，漂移分支没有。
12. **轮恢复升力**（driving/wheel-recovery.ts:85-89）：1–3 轮命中而补测 4 轮全中时每切片 `v.y += 0.18`（净 +31.2 m/s² 向上）。本赛道是否会触发 **不确定**（需要赛道网格边缘与墙的相对位置）。

### 6.2 headless 与真实游戏循环的差异

| 项 | headless（env/…） | 真实游戏 | 影响 |
|---|---|---|---|
| 氮气无缝 | 从不调用 `queueNitroSeamless` | `NitroSeamlessQueue`：`auto` 每帧排队，`manual` 把失败的按下缓冲 200 ms（input/nitro-seamless.ts:24-52；timeattack/stage-update.ts:95；timeattack/driving-input-bridge.ts:217-219） | 真实游戏可以在上一个加速归零的**那个切片**接上氮气，或把早按的氮气补上；headless 里早按/晚按都直接失败。 |
| 帧节奏 | 固定 4 ms（env/env.mjs:23, 503） | 每渲染帧一次，elapsed 取整后 16/17 ms 交替 → 8 个 2 ms 切片 + 1 个 1 ms 切片（vehicle/frame-clock.ts:33-43；vehicle/normal-race-coordinator.ts:103-105） | 帧级检查（dual、显示速度、撞墙结算、动画槽）的相位不同；切片积分相同。 |
| 每局第一帧 | `clock.lastMs = 0` → 第一帧 0 切片（env/env.mjs:446-450 之后 `synchronizeClock(0)`） | 非驾驶阶段每帧 `synchronizeClock`（timeattack/driving-loop.ts:116, 126） | headless 第一次决策只推进 12 ms。 |
| 动画槽 | 4 ms 时基的复刻状态机，片段长写死 666 / 700 ms（env/kart-animation.mjs:29-33） | kartView 控制器，`presentationClockMs` 时基（timeattack/stage-update.ts:130-135） | 槽切换的量化粒度不同；片段长来自 1587 的模型资产（**不确定**是否随版本变）。 |
| `driftGaugeReset` | `true`（`data/vehicle-config-1587.json:68`）→ `preserveDriftChargeAfterCollision` 生效：漂移撞墙 pending ×0.7，充能器激活时 ×100 | 来自 visual 配置（driving/physics-parameters.ts:156） | 与浏览器一致（本文初稿写"没有这个键"，是错的；2026-12-11 核对 JSON 后更正）。 |
| `speedRaceMode` | `undefined`（env/world.mjs:150） | 传模式 token（generated/timeattack.js:94） | 所有 `kind === "grip"` 判断在两边都是 false（时间赛）。 |
| `setDualBoostAuto` | 不调用，用默认 true/true（generated/driving.js:64-65） | `applyRaceOptions` 用游戏选项（app/race-configuration.ts:52） | 选项关时真实游戏要在 622–933 ms 内再按一次氮气键才 dual；headless 永远自动。 |
| 自动复位 / 检查点复位 / rail reset | 不处理；用 off-track / stalled / airborne 终止（env/env.mjs:609-634） | 持续撞墙 > 1 s、障碍 > 0.4 s 等触发 `automaticResetRequest`（driving/automatic-reset.ts:27-71；timeattack/driving-loop.ts:100, 124） | 真实游戏里卡墙会被拉回检查点。 |
| 自动前进 / 手柄 | 无 | `autoForward`（timeattack/driving-input-bridge.ts:41-50, 154） | 不影响物理口径。 |

---

## 7. 开放问题 / 不确定

1. `driftGaugeReset` 在真实游戏里对 1587 的取值（决定漂移撞墙的 ×0.7 / ×100 是否存在）。
2. 1:32.320 的记录是在“氮气无缝”开还是关的情况下跑的（决定 headless 是否系统性低估了氮气衔接）。
3. village_R01 的坡度分布：坡度力是 58.8·tanθ，3° 就有 3.08 m/s²；本文件没有赛道高程数据，无法给出各段数值。
4. 车身与路面法线的贴合程度（§2.3 的坡度公式假设贴合）。
5. 赛道网格边缘与墙的距离（决定 §6.1 第 12 条的轮恢复升力是否可触发）。
6. 真实 kartView 动画控制器的片段时长是否与 env/kart-animation.mjs 写死的 666 / 700 ms 一致（注释说是在浏览器里读出来的）。
7. `tachometerIncGauge` 的 120 km/h 门槛用的是上一帧末速度；headless 4 ms 帧与浏览器 16.7 ms 帧在阈值附近会有 ≤ 1 帧的判定差。
8. 轮胎分支里 `driftDecay > 0` 时 `ordinaryTurn = false`（无 cornerDraw），所以漂移结束后 0.2 s 内仍是漂移轮胎模型；这对出弯速度的影响没有量化。
