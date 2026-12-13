# 引擎地图：按键路径 / 1587 调校 / headless 保真度 / 观测盲点

本文只做代码静态阅读，不运行游戏、训练或评测。

- native 代码：`../KartSim/client/src`（下称 `K/…`）
- RL 代码：`.`（下称 `R/…`）
- `R/env/env.mjs` 在本次阅读期间被改过（mtime 2026-12-11 09:37，866 行），本文行号以该版本为准；其余 `R/env/*.mjs`、`R/data/vehicle-config-1587.json`、`K/` 下文件均未在本次会话中变化。
- `R/tools` 下没有生成 `vehicle-config-1587.json` 的脚本；全仓库只有 `R/env/world.mjs:19,32-35` 读它。捕获来源只有 JSON 自带的 `"source": "cn-server-capture+p3543-launcher-v2"` 与 `"parameterFile": "kart_/zenithXUN/param@cn.xml"`（`R/data/vehicle-config-1587.json:2-3`）。
- 凡标"推导"的数字是我按代码算术算出来的，不是代码里的常量。

---

## 1. 按键路径

### 1.1 决策五元组 → 原生事件

1. 动作空间 5 个 head：direction 4 / throttle 3 / drift 2 / nitro 2 / instant 2（`R/env/action.mjs:21-22`）。`normalizeAction` 只做截断取整和夹取（`R/env/action.mjs:28-42`）。
2. 决策 → 期望按键（`R/env/action.mjs:44-53`）：
   - `left = direction ∈ {1,3}`，`right = direction ∈ {2,3}`
   - `forward = throttle === 0`，`reverse = throttle === 2`
   - `drift = drift === 1`
3. `applyAction` 把"上一决策的期望键"与"本决策的期望键"做差，只对变化的键生成原生 `{action, down}` 事件（`R/env/action.mjs:59-81`）：
   - 先发释放，顺序 drift → forward → reverse → left → right（`R/env/action.mjs:70-74`）
   - 再发按下，顺序 forward → reverse → left → right → drift（`R/env/action.mjs:77-81`）
4. 事件直接喂给原生 `DrivingInputAccumulator.dispatch(events, report)`（`R/env/action.mjs:94`；累加器见 `K/input/driving-input.ts:54-230`）。headless 不经过 `GameplayInputQueue`。
5. 累加器对每个事件调用 `dispatchOne`（`K/input/driving-input.ts:145-203`），并把产生的 effect 通过 `report` 回调出去：
   - SteerLeft/SteerRight：按下即 `setRawSteer(±1)`，松开时若另一侧仍按住则回落到另一侧（`K/input/driving-input.ts:147-166,217-229`）
   - Forward/Reverse：只改 `forwardSource`/`reverseSource` 和 `actionMarkerWord`（`K/input/driving-input.ts:167-176`）
   - Drift：改 `rawDriftHeld`，按下时 `driftPressCount++`，松开时 `driftStartedThisHold = false`（`K/input/driving-input.ts:177-187`）
   - UseItemOrBooster / GaugeState / ReorderItems / Reset：只有 `down` 事件上报（`K/input/driving-input.ts:188-199`）
6. `snapshot()` 产出物理读的 7 个字段：`forward, reverse, steer, rawSteer, steeringInverted, rawDriftHeld, derivedDriftHeld, actionMarkerWord`（`K/input/driving-input.ts:112-123`）。headless 每个 4 ms 更新都重新取一次（`R/env/env.mjs:528`）。
7. effect 交给车辆：`vehicle.handleDrivingCommand(effect, input.snapshot())`（`R/env/action.mjs:96-101`），对应 `handleVehicleDrivingCommand`（`K/driving/vehicle-commands.ts:77-135`）。

### 1.2 漂移和弦（drift chord）——最容易踩的语义

`updateDriftChord` 在每个 SteerLeft/SteerRight/Drift 事件后都会跑（`K/input/driving-input.ts:155,165,186,205-215`）：

- 按下事件：只有当 `rawDriftHeld && rawSteer !== 0 && !driftStartedThisHold` 时才上报 `drift-start`，方向取 `sign(rawSteer)`，并置 `driftStartedThisHold = true`（`K/input/driving-input.ts:206-211`）。
- 任何松开事件（转向键或漂移键）：无条件上报 `drift-stop`（`K/input/driving-input.ts:212-214`）→ `vehicle.stopDrift()`（`K/driving/vehicle-commands.ts:94-98`）→ `activeDrift = false; delayedDriftRequest = false`（`K/driving/vehicle-commands.ts:494-504`）。

由此得到三条对策略很硬的约束（浏览器与 headless 完全一致，因为是同一份累加器）：

1. **漂移中松开任一转向键 = 漂移结束**，而且因为 `driftStartedThisHold` 只在漂移键松开时复位（`K/input/driving-input.ts:184`），再按转向键不会重新触发 `drift-start`。要重新起漂必须先松开漂移键至少一个决策，再按住。
2. direction = 3（左右同按）时：先左后右，`drift-start` 在左键按下时以 `+1` 触发，右键按下把 `rawSteer` 改成 `-1` 但不再触发（`K/input/driving-input.ts:148-160,207`）→ 漂移方向 +1、转向 -1。
3. `drift-start` 到达车辆时若 `driftDecay > 0` 会被**整个忽略**（`K/driving/vehicle-commands.ts:84-93`）。`driftDecay = 2 × driftTrigTime = 0.4 s`（1587：`K/driving/steering-tires.ts:169-170`），按 2 ms 子步递减（`K/driving/steering-tires.ts:245`）。所以一次漂移结束后的 0.4 s 内新的起漂无效；这段时间 `state.drifting` 仍为 true（`K/driving/frame-pipeline.ts:199-203`），观测上只能看到"还在漂"。

headless 的事件顺序（先放漂移键再放转向键、先按转向再按漂移，`R/env/action.mjs:68-81`）是为了让和弦看到与浏览器一致的 `rawDriftHeld`/`rawSteer`。

### 1.3 nitro / instant 的上升沿

- nitro：`nitroEdge = a[3] === 1 && prev[3] === 0`，触发时在同一批里 push `UseItemOrBooster down` 再 `up`（`R/env/action.mjs:83-88`）。累加器只在 down 上报 `use-item-or-booster`（`K/input/driving-input.ts:188-190`）。
- instant：`instantEdge = a[4] === 1 && prev[4] === 0`，push `GaugeState down` + `up`（`R/env/action.mjs:89-92`），上报 `instant-acceleration`（`K/input/driving-input.ts:197-199`）。
- 连续多拍输出 1 不会重复触发（等同按住一个键）；要再按一次必须先输出 0 至少一拍。16 ms 决策下最短按-放周期是 2 拍 = 32 ms。
- 浏览器里真实键盘的自动重复 keydown 被队列丢弃（`K/input/gameplay-input-queue.ts:104-109,122-125`），所以"按住不放只触发一次"两边一致。

nitro 被车辆接受的条件（`startVehicleNormalBooster`，`K/driving/booster-state.ts:64-90`）：

- `physicsState` 必须是 0 或 18（`K/driving/booster-state.ts:67`）
- **油门必须按着** `input.forward > 0`（`K/driving/booster-state.ts:67`）
- 第一个槽是 6（普通氮气）且未被禁用（`K/driving/booster-state.ts:68-71`）
- 成功后 `physicsState = 3`、`stateRemainingMs = normalBoosterTime = 3112`（`K/driving/booster-state.ts:77-82`）

instant 被接受的条件：`instAccelGaugeLength > 0 && instantGauge >= instAccelGaugeMinUsable`（400）（`K/driving/vehicle-commands.ts:108-111`）；之后 `instantAccelerationActive` 一直为真直到气槽按 1000/s 耗尽（`K/driving/collision-gauges.ts:96-100`）。

### 1.4 按住键跨决策

- 累加器是电平保持的：`leftHeld/rightHeld/forwardSource/reverseSource/rawDriftHeld` 跨决策保留（`K/input/driving-input.ts:55-69`）；headless 只在期望值变化时发事件（`R/env/action.mjs:70-81`），所以"按住"= 零事件 = snapshot 不变。
- `forwardBatchGate` 默认为 false，且全仓库没有任何调用者（只有 `K/input/driving-input.ts:66,88-92,133-139`），浏览器和 headless 都是死代码。
- `swapForwardReverse` / `invertSteering` 默认 false，只在道具赛多人会话里设置（`K/input/driving-input.ts:125-131`；`K/input/README.md` 末段）。

### 1.5 命令分发：浏览器 vs headless

浏览器每帧 `drainDrivingInput(effectiveNowMs, rawNowMs)`（`K/timeattack/driving-loop.ts:114`）→ `drainTimeAttackDrivingInput`（`K/timeattack/driving-input-bridge.ts:90-127`）→ 每个 effect 走 `routeBaseDrivingCommand`（`K/timeattack/driving-input-bridge.ts:157-180`）+ `routeTimeAttackRaceCommand`（`K/timeattack/driving-input-bridge.ts:182-223`）。

| effect | 浏览器 | headless |
|---|---|---|
| drift-start / drift-stop / forward-* / reverse-* | `physics.handleDrivingCommand`（`K/timeattack/driving-input-bridge.ts:159-178`） | `vehicle.handleDrivingCommand`（`R/env/action.mjs:100`） |
| forward-down | 窗口内 `startRaceBooster()`；然后 `startPlayBooster(snapshot)`（`K/timeattack/driving-input-bridge.ts:208-213`） | 同样顺序（`R/env/action.mjs:101-105`） |
| forward-up | 窗口内 `startRaceBooster()`；`resetTacho1InputMode`（`K/timeattack/driving-input-bridge.ts:187-192`） | 窗口内 `startRaceBooster()`；无 tachometer（`R/env/action.mjs:106-108`） |
| use-item-or-booster | `nitroSeamless.press(...)` 返回 false 才 `handleDrivingCommand`（`K/timeattack/driving-input-bridge.ts:214-221`） | 直接 `handleDrivingCommand`（`R/env/action.mjs:100`） |
| instant-acceleration / reorder-items | 仅 `phase === racingPhase` 才转发（`K/timeattack/driving-input-bridge.ts:201-207`） | 总是转发（`R/env/action.mjs:100`） |
| reset | 竞速阶段 `handleSpeedReset(true)`（`K/timeattack/driving-input-bridge.ts:196-200`） | 不会产生（无对应 head） |

`acceptsTimeAttackInput` 只是"非暂停"（`K/generated/multiplayer.js:480-482`），所以倒计时阶段 forward/nitro 命令照常进车辆，但 instant 被丢弃。

### 1.6 起步喷窗口

- 浏览器规则：`isStartBoosterWindow(now) = startAtMs !== 0 && startAtMs + 100 >= now && startAtMs - 100 <= now`（`K/timeattack/lifecycle.ts:172-177`），`now` 是该帧的 `effectiveNowMs`（`K/timeattack/driving-loop.ts:97,114`）。
- headless 规则：`startWindowUntilMs > 0 && nowMs >= raceStartMs - 100 && nowMs <= raceStartMs + 100`，`raceStartMs = 0`（`R/env/env.mjs:489-491`，`raceStartMs` 在 `R/env/env.mjs:348`）。16 ms 决策时落在窗口内的是 `nowMs = 0,16,32,48,64,80,96` 共 7 拍。
- 窗口内每次 forward-down **和** forward-up 都会调 `startRaceBooster()`（`R/env/action.mjs:101-108`；浏览器 `K/timeattack/driving-input-bridge.ts:187-190,208-211`）。
- `startVehicleRaceBooster`：要求 `physicsState === 0`，置 `physicsState = 1`、`stateRemainingMs = startBoosterTimeSpeed = 1400`（`K/driving/vehicle-commands.ts:394-403`）。state 1 下驱动力换成 `startForwardAccelSpeed`（3955.56），并按动画槽乘 `transAccelFactor` 或 `boostAccelFactor`（`K/driving/continuous-motion.ts:163-172`）。
- 松油门会取消任何加速状态（13..16 除外）：`K/driving/vehicle-commands.ts:122-128`。
- 因为窗口内可以反复按，**最后一次按下的时刻决定起步喷的剩余时长**；headless 最晚 96 ms，浏览器最晚 +100 ms。
- 观测里的 `start_window` 特征持续 1200 ms（`R/env/env.mjs:29,476-478`；`R/env/observation.mjs:214`），比真实窗口长得多；`R/env/env.mjs:484-488` 的注释说明这是有意的。

### 1.7 输入层特性：headless 复现了什么、没复现什么

| 特性 | 浏览器 | headless | 结论 |
|---|---|---|---|
| 键盘事件队列 | `GameplayInputQueue.drain()` 每帧一次（`K/input/gameplay-input-queue.ts:48-65`） | 绕过队列，直接 `accumulator.dispatch`（`R/env/action.mjs:94`） | 语义差异见下 4 条 |
| 按键自动重复 | `event.repeat` 且未松开过的 keydown 被丢弃（`K/input/gameplay-input-queue.ts:104-109,122-125`） | 由策略的 0→1 边沿代替 | 等效 |
| 队列上限 | 31 条键盘记录，超出丢最旧（`K/input/gameplay-input-queue.ts:136-143`） | 无 | 实际不可达 |
| 触屏/键盘去重 | 同向重复边沿被吞、一种输入持有时另一种不产生 transition（`K/input/gameplay-input-queue.ts:75-82,145-150`） | 无 | 实时浏览器注入走的是 `setTouchAction`（`R/tools/live-browser/policy-page.fixedstep.template.js:242`），这条在浏览器里是生效的 |
| 失焦/进入输入框 | `cancelGameplayInput` → `drivingInput.cancel()` + `physics.cancelControls()`（`K/input/gameplay-input-queue.ts:118-134`；`K/timeattack/driving-input-bridge.ts:97-105`） | 无 | 不影响正常比赛 |
| 氮气无缝 | 每帧 `nitroSeamless.update(physics, effectiveNowMs)`（`K/timeattack/stage-update.ts:95`）；模式 off/auto/manual（`K/input/nitro-seamless.ts:7-52`） | 无；等价于 off | **只与默认设置一致**。默认是 off（`K/input/touch-driving-controls.ts:66-72`，localStorage 持久，`K/input/touch-driving-controls.ts:615-622`）。auto 模式下每帧 `queueNitroSeamless()`，子步里一旦条件满足立刻自动放氮气（`K/input/nitro-seamless.ts:38-40`；`K/driving/frame-pipeline.ts:110-111`）；manual 模式把失败的按下缓冲 200 ms 重试（`K/input/nitro-seamless.ts:24-31,42-51`） |
| 自动前进 | `AutoForwardAssist`，仅触屏按下 forward 后 armed，任意键盘按下即取消（`K/input/auto-forward.ts:12-61`；`K/timeattack/driving-input-bridge.ts:108-110,153-155`） | 无 | 键盘/注入路径下不生效 |
| 手柄 | 每帧 poll 合并进 transitions（`K/timeattack/driving-input-bridge.ts:111-113`） | 无 | 无关 |

---

## 2. 调校：1587 用的是哪些值、从哪来

### 2.1 浏览器里的来源链（headless 不走这条链）

1. 车库目录里取该车的 `engineGrade` 等元数据（`K/timeattack/race-asset-builder.ts:117-121`）。
2. `createVehicleParameters` → `VehicleSpecCatalog`：`kartspec.csv` 行 →（`local-p3553+launcher-v2` 行）`applyDefaultExceed` → 管理员覆盖（`K/physics/catalog.ts:124-127,86-92`；`K/physics/default-exceed.ts:86-102`；`K/physics/managed-vehicle.ts:15-31`）。
3. `tuneSpec` = `e6(spec, engineGrade, garageState, speed)`：车库部件 / exceedType / 工厂改装 / 强化（`K/generated/library.js:5882-5952`，调用点 `K/timeattack/race-asset-builder.ts:147-148`）。
4. 有飞宠时 `applyFlyingPetSpec`（`K/timeattack/race-asset-builder.ts:152-157`）。
5. `finalizeSpec` = `h6`：把规格从"标准速"平移到所选速度档（`K/generated/library.js:5751-5769`，字段表 `K/generated/library.js:6129-6147,5771`）。
6. `physicsParams(body, runtime.visual, kartItem.engineGrade)` = `vehiclePhysicsParameters`（`K/vehicle/load-vehicle-asset.ts:233`；`K/driving/physics-parameters.ts:89-170`）：在这里才算出 `suspensionSpring = mass × 58.8 × 0.5`、`suspensionNegativeDamping = 0.2 × spring`、`chargerEnabled = (engineGrade === 9)`、`dualBoosterEnabled = (engineGrade > 6)`，并把 `visual.autoChargeLowSpeed / driftGaugeReset / wheelPosition` 塞进 tuning。
7. `new AL(physicsParams, collisionShape, raceOptions.booster !== 0, raceOptions.speed === 4)`（`K/timeattack/race-asset-builder.ts:274-279`；构造器 `K/generated/driving.js:47-49`）。

headless 直接 `new AL(vehicleConfig.tuning, vehicleConfig.dimensions)`（`R/env/world.mjs:145-155`），`teamBooster/teamBoosterDirect/externalTeamGauge/speedRaceMode/lteMotion/giant/checkClientFramerate` 全取默认值（`K/generated/driving.js:47-49`；`K/driving/construct-vehicle.ts:46-58`）。默认比赛选项 `speed 7, booster 0, version 国服`（`K/generated/app.js:79-85`；`K/generated/world.js:4142-4143`）下与浏览器一致。

### 2.2 捕获文件全字段（74 项，值取自 `R/data/vehicle-config-1587.json:4-79`）

单位说明：`ms` 来自 `K/physics/vehicle-detail-schema.ts:72` 的规则或代码里的 `* 1000`；其余按代码读法标注。`item*`/`animal*`/`super*`/`useExtended*` 只在道具赛被读（`itemEffects` / `itemMode` 在竞速赛为 undefined）。

| 字段 | 值 | 单位/含义 | 读取处 |
|---|---|---|---|
| draftMulAccelFactor | 1.1 | 倍率 | 竞速赛不读（只被拷贝 `K/driving/physics-parameters.ts:93`）；实际尾流用 `runtime.draftAccelerationScale`（`K/driving/continuous-motion.ts:176`，仅多人设置 `K/driving/vehicle-commands.ts:561`） |
| draftTick | 2000 | ms | 同上，不读（`K/driving/physics-parameters.ts:94`） |
| chargerEnabled | true | bool（= engineGrade 9） | `K/driving/initial-state.ts:260`；`K/driving/booster-state.ts:86,96,114`；`K/driving/drift-gauge.ts:55,102`；`K/driving/collision-gauges.ts:105,131`；`K/driving/motion-state.ts:71` |
| chargerSystemBoosterUseCount | 5 | 次 | `K/driving/booster-state.ts:95` |
| chargerSystemUseTime | 3750 | ms | `K/driving/booster-state.ts:107-110` |
| dualBoosterEnabled | true | bool（= engineGrade > 6） | `K/driving/booster-state.ts:167`；`K/timeattack/stage-update.ts:219` |
| dualBoosterTickMin | 20 | 氮气时长的百分比 | `K/driving/booster-state.ts:186` |
| dualBoosterTickMax | 30 | 氮气时长的百分比 | `K/driving/booster-state.ts:187` |
| dualMulAccelFactor | 1.07 | 倍率 | `K/driving/continuous-motion.ts:178` |
| dualTransLowSpeed | 100 | km/h | `K/driving/booster-state.ts:132,207` |
| mass | 100 | 质量 | `K/driving/initial-state.ts:264`（`massGravityForce = mass × 9.8`）；`K/driving/continuous-motion.ts:278`；`K/driving/surface-forces.ts:125,138`；`K/driving/rail-dynamics.ts:214` |
| suspensionSpring | 2940.0002 | 力/位移 | `K/driving/initial-state.ts:248` → `K/driving/surface-forces.ts:65` |
| suspensionPositiveDamping | 0 | — | `K/driving/initial-state.ts:249-250` → `K/driving/surface-forces.ts:66` |
| suspensionNegativeDamping | 588.00006 | — | `K/driving/initial-state.ts:251-252` → `K/driving/surface-forces.ts:67` |
| airFriction | 3 | 1/s（线性阻尼） | `K/driving/continuous-motion.ts:244-252` |
| dragFactor | 0.663 | 二次阻尼系数 | `K/driving/initial-state.ts:247` → `liveDragFactor`；`K/driving/continuous-motion.ts:262` |
| forwardAccel | 2304 | 力（÷mass = 23.04 m/s²） | `K/driving/initial-state.ts:246` → `liveForwardAccel`；`K/driving/continuous-motion.ts:160-161` |
| backwardAccel | 1825 | 力 | `K/driving/continuous-motion.ts:213` |
| gripBrake | 2070 | 力 | `K/driving/continuous-motion.ts:235`；`K/driving/rail-dynamics.ts:153` |
| slipBrake | 1415 | 力 | `K/driving/continuous-motion.ts:235` |
| maxSteerDeg | 10 | 度 | `K/driving/steering-tires.ts:101`；`K/driving/rail-dynamics.ts:170` |
| steerConstraint | 25.468 | m/s，衰减尺度 `exp(-|v_fwd|/c)` | `K/driving/steering-tires.ts:103-106` |
| frontGripFactor | 5 | — | `K/driving/steering-tires.ts:153,194,209,221,229,260,267,297` |
| rearGripFactor | 5 | — | `K/driving/steering-tires.ts:195,212,224,231,262,269,299` |
| driftTrigFactor | 0.2 | — | `K/driving/steering-tires.ts:154` |
| driftTrigTime | 0.2 | 秒 | `K/driving/steering-tires.ts:169`；`K/driving/rail-capture.ts:101-102` |
| driftSlipFactor | 0.2 | — | `K/driving/steering-tires.ts:201-202,214-215,226-227,233-234,264-265` |
| driftEscapeForce | 4916 | 力（单子步漂移的驱动力） | `K/driving/continuous-motion.ts:187` |
| cornerDrawFactor | 0.253 | — | `K/driving/steering-tires.ts:306` |
| driftLeanFactor | 0.06 | — | `K/driving/steering-tires.ts:236` |
| steerLeanFactor | 0.01 | — | `K/driving/steering-tires.ts:272` |
| driftMaxGauge | 3860 | 气槽单位 | `K/driving/drift-gauge.ts:41,64`；`K/driving/motion-state.ts:77`；`K/driving/collision-gauges.ts:86,162,185`；`K/driving/vehicle-commands.ts:436`；`K/driving/contact-preparation.ts:77,88`；`K/driving/reset-runtime.ts:119`；`K/driving/tachometer.ts:117,121` |
| driftGaguePreservePercent | 0.7 | 比例 | `K/driving/drift-gauge.ts:94,102-104` |
| wallCollGaugeCooldownTime | 3000 | ms | `K/driving/collision-gauges.ts:154,184,197`；`K/driving/reset-runtime.ts:111`；`K/driving/tachometer.ts:146` |
| wallCollGaugeMaxVelLoss | 200 | km/h | `K/driving/collision-gauges.ts:207` |
| chargeInstAccelGaugeByBoost | 0.02 | 槽容量比例/秒 | `K/driving/collision-gauges.ts:104` |
| chargeInstAccelGaugeByGrip | 0.07 | 槽容量比例/秒 | `K/driving/collision-gauges.ts:104` |
| chargeInstAccelGaugeByWall | 0.15 | 槽容量比例/次 | `K/driving/collision-gauges.ts:132-134` |
| chargeInstAccelGaugeByBoostAdded | 0.03 | 槽容量比例/秒（充能激活时） | `K/driving/collision-gauges.ts:106` |
| chargeInstAccelGaugeByWallAdded | 0.09 | 槽容量比例/次（充能激活时） | `K/driving/collision-gauges.ts:132` |
| instAccelFactor | 1.19 | 倍率 | `K/driving/continuous-motion.ts:181` |
| instAccelGaugeCooldownTime | 3000 | ms | `K/driving/collision-gauges.ts:115,141` |
| instAccelGaugeLength | 2000 | 槽单位（1000/s 消耗） | `K/driving/collision-gauges.ts:94-99,116,142`；`K/driving/vehicle-commands.ts:109`；`K/driving/tachometer.ts:53,106,112` |
| instAccelGaugeMinUsable | 400 | 槽单位 | `K/driving/vehicle-commands.ts:109`；`K/driving/tachometer.ts:107` |
| instAccelGaugeMinVelBound | 0 | km/h | `K/driving/collision-gauges.ts:143` |
| instAccelGaugeMinVelLoss | 50 | km/h | `K/driving/collision-gauges.ts:127` |
| wallCollGaugeMinVelBound | 200 | km/h（低于它 instant 倍率 ×2） | `K/driving/continuous-motion.ts:182`；`K/driving/tachometer.ts:139`；`K/driving/collision-gauges.ts:186` |
| wallCollGaugeMinVelLoss | 50 | km/h | `K/driving/collision-gauges.ts:208` |
| normalBoosterTime | 3112 | ms | `K/driving/booster-state.ts:77,183` |
| teamBoosterTime | 4350 | ms（仅组队） | `K/driving/booster-state.ts:77,183` |
| startBoosterTimeSpeed | 1400 | ms | `K/driving/vehicle-commands.ts:399` |
| startForwardAccelSpeed | 3955.556 | 力 | `K/driving/continuous-motion.ts:164` |
| transAccelFactor | 1.85974 | 倍率（变形动画槽） | `K/driving/continuous-motion.ts:170`；`K/driving/rail-dynamics.ts:143` |
| boostAccelFactor | 1.534 | 倍率（普通动画槽） | `K/driving/continuous-motion.ts:171`；`K/driving/rail-dynamics.ts:144` |
| driftBoostMulAccelFactor | 1.42 | 倍率（state 2 小喷） | `K/driving/continuous-motion.ts:174` |
| driftBoostTick | 500 | ms | `K/driving/vehicle-commands.ts:141-142` |
| useTransformBooster | true | bool | `K/driving/continuous-motion.ts:169`；`K/driving/rail-dynamics.ts:142` |
| chargeBoostBySpeed | 350 | 气槽/秒 | `K/driving/motion-state.ts:70`；`K/driving/contact-preparation.ts:89` |
| chargeBoostBySpeedAdded | 350 | 气槽/秒（充能激活时） | `K/driving/motion-state.ts:72` |
| driftGaugeFactor | 2 | 倍率（充能激活时的漂移集气） | `K/driving/drift-gauge.ts:56` |
| motorcycleType | false | bool | `K/driving/steering-tires.ts:92`；`K/driving/presentation-view.ts:140` |
| speedSlotCapacity | 2 | 槽数 | `K/driving/initial-state.ts:261` |
| autoChargeLowSpeed | 120 | km/h | `K/driving/contact-preparation.ts:94`；`K/driving/collision-gauges.ts:102`；`K/driving/tachometer.ts:48` |
| driftGaugeReset | true | bool | `K/driving/drift-gauge.ts:93` |
| wheelPosition | 0.8 | 轮位比例 | `K/driving/wheel-probe.ts:119-120` |
| itemSlotCapacity | 2 | 槽数 | `K/driving/item-mode.ts:75`（道具赛） |
| itemBoosterTime | 3000 | ms | `K/driving/item-mode.ts:51`（道具赛） |
| startBoosterTimeItem | 1000 | ms | `K/driving/vehicle-commands.ts:399`（道具赛） |
| startForwardAccelItem | 2304 | 力 | `K/driving/continuous-motion.ts:164`（道具赛） |
| boostAccelFactorOnlyItem | 1.5 | 倍率 | `K/driving/continuous-motion.ts:171`（道具赛） |
| useExtendedAfterBooster | false | bool | `K/driving/item-effects.ts:574`（道具赛） |
| useExtendedAfterBoosterMore | false | bool | `K/driving/item-effects.ts:574`（道具赛） |
| animalBoosterTime | 4000 | ms | `K/driving/item-mode.ts:49`（道具赛） |
| superBoosterTime | 3500 | ms | `K/driving/item-mode.ts:50`（道具赛） |

碰撞尺寸（`R/data/vehicle-config-1587.json:80-86`）：`rawHalfWidth 0.720975, rawHalfLength 0.969122, scaleX 1, scaleY 1, rawHeight 1`；浏览器里来自模型根包围盒 + `footprintExtent0/1`（`K/vehicle/load-vehicle-asset.ts:234-237`）。

### 2.3 捕获值与代码公式的自洽性（都成立）

- `suspensionSpring = fround(fround(100 × 58.80000305175781) × 0.5) = 2940.0002`，`suspensionNegativeDamping = fround(2940.0002 × 0.2) = 588.00006`（`K/driving/physics-parameters.ts:91,106`）→ 捕获值就是 `vehiclePhysicsParameters` 的输出，不是原始 CSV。
- `chargerEnabled = true` 与 `dualBoosterEnabled = true` 同时成立 → `engineGrade === 9`（`K/driving/physics-parameters.ts:95,98`）。
- `startForwardAccelSpeed = 2304 × 1.8 − 191.644 = 3955.556`（`K/physics/body-param.ts:23-30` 的 1.8 档）→ 起步加速倍率 1.8。
- 相对国服标准速基线（`K/physics/speed-baseline.ts:17-28,66`）的差：`forwardAccel 2304 − 2150 = +154`；`steerConstraint 25.468 − 22.25 = +3.218`；`driftEscapeForce 4916 − 2600 = +2316`；`transAccelFactor 1.85974 − (−0.0045) = 1.86424`；`boostAccelFactor 1.534 − (−0.006) = 1.54`；`driftMaxGauge 3860 − 4300 = −440`；`normalBoosterTime 3112 = 3000 + 112`；`teamBoosterTime 4350 = 4500 − 150`。
- exceed 相关 12 项与 `PRESET_3` 完全一致（`K/physics/default-exceed.ts:52-59` + `PRESET_2` 的 `wallCollGaugeMinVelBound 200`），即捕获对应 `defaultExceedType = 3` 或服务器行已含同样数值。

### 2.4 被 driving 代码读取但捕获里缺失/默认的字段

- **竞速赛字段：没有缺失。** 我用脚本比对了 `K/driving/*.ts`（非 test、非 item-*）里所有 `tuning.X` 读取与 JSON 的 74 个键：全部命中。
- 只在道具赛读取、捕获里没有的字段（`launchTurns, spinTurns, launchHeight, launchAirMs, escapeImmunityMs, pullAcceleration, pullMaximumSpeed, knockback*, slowDriveScale, slowDragScale, shrinkDriveScale, trap*`，`K/driving/item-effects.ts:574-890`）：竞速赛 `itemEffects` 为 undefined，不受影响。
- 规格表 91 列里其余列（`antiCollideBalance, chargeAntiCollideBalance, footprintExtent0/1, defaultExceedType, default*Type, partsLocks, specialSlotCapacity, effectSetupSelectorByte, vehicleFunction*`，`K/physics/fields.ts:2-29`）不进入 `vehiclePhysicsParameters`（`K/driving/physics-parameters.ts:92-169`），AL 根本看不到。
- `tuning.draftMulAccelFactor` / `draftTick` 在捕获里但竞速赛不读（见上表）。

### 2.5 捕获文件与线上游戏可能不同的字段

| 变量 | 影响哪些 tuning 字段 | 线上位置 | headless |
|---|---|---|---|
| 车库部件（引擎/把手/车轮/氮气） | `transAccelFactor, steerConstraint, driftEscapeForce, normalBoosterTime`（xun 代：原厂值换成装备值） | `K/generated/library.js:5882-5950` | 冻结为原厂 |
| 车库 exceedType（1..10） | 12 个 exceed 字段 | `K/generated/library.js:5888-5897`；预设 `K/physics/default-exceed.ts:4-74` | 冻结为 PRESET_3 |
| 工厂改装 / 强化 | 任意规格字段 | `K/generated/library.js:5946-5951`（`g20` / `u20`） | 冻结 |
| 飞宠 | 飞宠 tune group 的字段 | `K/timeattack/race-asset-builder.ts:152-157` | 冻结（无飞宠） |
| 速度档 ≠ 7 或版本 ≠ 国服 | `z20` 的 19 项 + `steerLeanFactor, normalBoosterTime, teamBoosterTime` | `K/generated/library.js:5751-5769,6129,5771`；表 `K/physics/speed-baseline.ts:33-97` | 冻结为标准速 |
| `engineGrade` | `chargerEnabled`, `dualBoosterEnabled` | `K/driving/physics-parameters.ts:95,98` | 冻结为 9 |
| 车辆 param 文件的 visual 字段 | `autoChargeLowSpeed, driftGaugeReset, wheelPosition` | `K/generated/vehicle.js:2943,2958,2961` | 冻结为 120 / true / 0.8 |
| 动画资产（`TransformTime`, `isTransformAutoCharge`, clip `maximum`） | 不进 tuning，但决定动画槽 | `K/generated/vehicle.js:2959,2962`；`K/generated/library.js:6579-6590` | `R/env/kart-animation.mjs:29-32` 硬编码 700 / true / 666 |
| 管理员覆盖 | 任意 | `K/physics/managed-vehicle.ts:15-31` | 冻结 |
| 服务器 CSV 行本身 | 全部 | `"source": "cn-server-capture+p3543-launcher-v2"` | 冻结 |
| 比赛选项 `booster !== 0` | `teamBooster`（槽 14、`teamBoosterTime`） | `K/timeattack/race-asset-builder.ts:277-279` | 恒 false |
| 比赛选项 `speed === 4` | `driftMaxGauge = 1`（无限氮气）、`teamBoosterDirect` | `K/generated/vehicle.js:6190`；`K/timeattack/race-asset-builder.ts:278` | 恒 false |

### 2.6 由 1587 数值直接推出的控制相关量（推导）

- 氮气 3112 ms。双重氮气窗口：`tick = 3112/100 = 31.12`，`min = trunc(31.12 × 20) = 622 ms`，`max = trunc(31.12 × 30) = 933 ms`（`K/driving/booster-state.ts:183-187`）。自动双重（默认）下在 elapsed = 933 ms 自动进入 state 10（`K/driving/booster-state.ts:145-153`），持续到 3112 ms，即 2179 ms ≈ 氮气时长的 70%。
- 手动双重（关闭"自动双重氮气"选项时）的第二次按键窗口是 elapsed ∈ [622, 983] ms 且显示速度 ≥ 100 km/h（`K/driving/booster-state.ts:199-210`）。
- 倍率：普通氮气 = `boostAccelFactor 1.534`，动画槽 ∈ {2,4,5,6} 且 state ≠ 2 时 = `transAccelFactor 1.85974`；state 10 再 × `1.07`（`K/driving/continuous-motion.ts:166-179`）。小喷（state 2）= 1.534 × 1.42 = 2.178，持续 500 ms。
- 瞬间加速倍率 = 1.19；显示速度 < 200 km/h 时 ×2 = 2.38（`K/driving/continuous-motion.ts:180-186`）。槽 2000，按 1000/s 消耗（满槽 2 s，最低可用 400 → 0.4 s）；充能：state 0 时 140/s，boosting 时 40/s（充能激活 +60/s），撞墙一次 +300（充能激活 +180，需 500 ms 内掉速 ≥ 50 km/h，冷却 3000 ms）（`K/driving/collision-gauges.ts:92-149`）。
- 起步喷：1400 ms，驱动力 3955.556 × 倍率（1.85974 或 1.534）。
- 漂移：触发期 0.2 s，衰减 0.4 s；漂移结束后的 B50 窗口 0.5 s，期间按 forward 触发小喷（`K/driving/steering-tires.ts:156-172,319-323`；`K/driving/vehicle-commands.ts:112-120,138-146`）。
- 漂移集气权重：窗口打开后 < 0.2 s 为 3×，< 0.5 s 为 1.5×，之后 1/(2t)；充能激活 ×2（`K/driving/drift-gauge.ts:45-57`）。撞墙保留 70%（`K/driving/drift-gauge.ts:90-105`）。
- 速度集气 350/s（充能激活 700/s），条件：`physicsState === 0`、有接触、无漂移窗口、显示速度 ≥ 120 km/h（`K/driving/contact-preparation.ts:83-95`；`K/driving/motion-state.ts:62-79`）。
- 充能：每用 5 次氮气激活一次，持续 3750 ms（`K/driving/booster-state.ts:83-105`）。

---

## 3. 保真度：浏览器每帧 vs headless 每 4 ms

### 3.1 浏览器一帧的顺序（单辆车的物理相关部分）

`updateTimeAttackStage`（`K/timeattack/stage-update.ts:71-363`）：

1. `effectiveNowMs = lifecycle.effectiveTime(rawNowMs)`（`:79`）。
2. 非暂停：`presentationClockMs += frameTimeSeconds × 1000`（`:92`）；`track.updateMovingRoads(effectiveNowMs)`（`:93`）；`nitroSeamless.update(physics, effectiveNowMs)`（`:95`）；`stage.updateDriving(rawNowMs)`（`:96`）。
3. `updateTimeAttackDriving`（`K/timeattack/driving-loop.ts:91-168`）：
   - `advanceResetCompletion` / `checkLowHeightReset` / `checkAutomaticReset`（`:98-100`）
   - 读上一帧的 route（`:102`）→ `lifecycle.tick`（`:104-110`，完赛判定在这里）→ `handleTimeAttackActions`（`:111`；`release-race` 解锁 `K/timeattack/action-dispatch.ts:124-128`，`finish` 上锁 `:190`）
   - `drainDrivingInput(effectiveNowMs, rawNowMs)`（`:114`）
   - 非驾驶阶段（phase 0/5）：只 `synchronizeClock` + 障碍物更新（`:115-122`）
   - `consumeRailResetRequest` → 复位（`:124,144-146`）
   - `coordinator.run(effectiveNowMs, drivingSnapshot)`（`:137`）→ `NormalObjectCoordinator.run`（`K/vehicle/normal-coordinator.ts:30-52`）：先按队列顺序跑 slot12（`K/vehicle/normal-race-coordinator.ts:115-119`：track、course、**kart.update**、obstacle、event），再跑 slot13 配对（course→kart：`runOuterRoutePass` + warpnext 落地 + `completeRailContactLanding` + `state.trackProgress`，`:88-106`；obstacle→kart `:75-77`；event→kart `:80-82`），最后 commit（`:107-109`）
   - `updateModeInventory()`（`:151`）
4. 回到 stage：`kartView.update(state, trunc(presentationClockMs), physics.consumeKartAnimationInput())` → `setAnimationSlot`（`:130-135`）。
5. `physics.driveCameraRuntime()`（`:183`；只写 view 对象，不改物理，`K/driving/presentation-view.ts:129-149`）。
6. `updateKartBoosterState` → 状态切换时 `kartView.enterDualUse()` → `setAnimationSlot`（`:301-303`；`K/app/race-services.ts:73-91`）。

帧时间来源：`nowMs = trunc(performance.now()) >>> 0`（`K/app/frame-loop.ts:129`），同一毫秒不重复推进（`:101-110`）；调度器在两次显示刷新之间用 MessageChannel 投递（`K/app/presentation-scheduler.ts:31-47,61-88`）。所以**游戏本身没有固定 4 ms 帧**：帧间隔是 1–9 ms 的墙钟整数毫秒，每次 `vehicle.update` 把经过的毫秒切成 ≤ 2 ms 的子步（`K/vehicle/frame-clock.ts:33-43`；`K/driving/frame-update.ts:96-104`）。

### 3.2 headless 每 4 ms / 每决策

每决策（`R/env/env.mjs:480-734`）：

1. `startBoosterWindow` 判定（`:489-491`）→ `applyAction`（`:494-497`）。
2. 循环 `UPDATES_PER_DECISION` 次（`:515`）：
   - `nowMs += 4`（`:516`）；用上一帧 route 判完赛（`:520-524`）
   - `vehicle.update(nowMs, input.snapshot(), track)`（`:528`）
   - `track.runOuterRoutePass(vehicle, before, after, tag => vehicle.handleRouteSurfaceTag(tag))`（`:531-532`）
   - `vehicle.state.trackProgress = route.distance`（`:567`）
   - `vehicle.updateModeInventory()`（`:574`）
   - `advanceKartAnimation(vehicle, kartAnimation, nowMs)`（`:586`）
3. 终止判定（`:622-647`）、奖励（`:649-687`）、观测（`:714-718`）。

### 3.3 差异清单

| # | 浏览器 | headless | 会不会改圈速 |
|---|---|---|---|
| F1 帧节奏 | 墙钟整数毫秒帧，1–9 ms；子步 1 或 2 ms（`K/app/frame-loop.ts:129`；`K/app/presentation-scheduler.ts:42-47`；`K/vehicle/frame-clock.ts:33-43`） | 固定 4 ms，每帧两个 2 ms 子步（`R/env/env.mjs:23,515-528`） | **会**。4 ms 网格只存在于自建的确定性浏览器驱动（`R/tools/live-browser/deterministic-run.js:8-15,138-152`），不是游戏本身的。真实游戏里按帧运行的逻辑（双重氮气刷新 `K/driving/frame-update.ts:112`、库存转换 `K/timeattack/driving-loop.ts:151`、动画槽 `K/timeattack/stage-update.ts:130-135`、撞墙结算 `K/driving/frame-update.ts:115`）节奏不同，积分切片也不同 |
| F2 起步丢 4 ms | 确定性驱动在 GO 帧前 `synchronizeClock(startAt)`，GO 帧零耗时，随后每帧 4 ms（`R/tools/live-browser/deterministic-run.js:163-165,172-177`）；决策 0 在 GO 帧之前生效，第一个决策区间只跑 `PER_DECISION - 1` 个 4 ms 更新（`:176-186`），并注明"零耗时的 GO 帧在游戏的时钟记账里仍占一个 4 ms 物理步" | 复位时 `synchronizeClock(0)`（`R/env/env.mjs:462`），而 `advance` 在 `lastMs === 0` 时返回 `elapsedMs = 0`（`K/vehicle/frame-clock.ts:33-34`），所以 `nowMs = 4` 那次更新没有物理（`R/env/env.mjs:516-528`）；首个决策只模拟 12 ms | **不会**（2026-12-11 核对，修正本文初稿的相反结论）：两边的决策 0 都在零耗时帧之前生效、第一个区间都是 12 ms 物理，之后每区间 16 ms；计时口径也相同——headless `finishTimeMs = nowMs - raceStartMs`（`R/env/env.mjs:573,670`）把零耗时那次更新也计成 4 ms，与浏览器 `life.finishElapsedMs` 的记账一致。所以确定性驱动下 headless 与浏览器逐帧等价，没有 4 ms 的悲观偏差。真实游戏（非确定性驱动）的 GO 帧不是零耗时，不在此列 |
| F3 倒计时锁定 | 建赛时 `setRaceMotionLocked(true)`（`K/timeattack/race-reset.ts:199`），GO 帧解锁（`K/timeattack/action-dispatch.ts:124-128`）；倒计时期间 kart.update 照常跑（phase 1 属于驾驶阶段，`K/generated/multiplayer.js:472-474`；`K/timeattack/driving-loop.ts:115-137`） | 永不锁定（`R/env/world.mjs:153`），只跑两帧探针（`R/env/env.mjs:459-463`） | 可能。① 悬挂未完全沉降就开始；② `startPlayBooster`（state 18）需要锁定+按住漂移（`K/driving/vehicle-commands.ts:409-415`），headless 永远进不去；③ 锁定期间用氮气不计入充能/成绩计数（`K/driving/booster-state.ts:83-88`），起步无氮气故无影响 |
| F4 命令路由 | 见 1.5 表；instant 仅竞速阶段（`K/timeattack/driving-input-bridge.ts:201-207`） | 全部 effect 直达 `handleDrivingCommand`（`R/env/action.mjs:96-101`） | 起步阶段 instant 会被 headless 接受（此时槽为 0，无实际效果） |
| F5 氮气无缝 | off/auto/manual（`K/input/nitro-seamless.ts:7-52`），每帧 update（`K/timeattack/stage-update.ts:95`） | 无（= off） | 仅当玩家开了 auto/manual 时**会**：auto 下氮气会在条件满足的第一时间自动释放 |
| F6 自动双重氮气 | `setDualBoostAuto(gameOptions.dualBoostAuto, kartId)`（`K/app/race-configuration.ts:52`；`K/driving/vehicle-commands.ts:27-30`），默认 true（`K/generated/world.js:3996`） | 类字段默认 true（`K/generated/driving.js:64-65`） | 仅当玩家关掉该选项时**会**：线上要手动二次按键，headless 仍自动 |
| F7 动画槽 | 资产驱动的 `vh` 类（`K/generated/library.js:6524-6600`，状态表 `:6937-6941`）+ `KartPresentationView.updateAnimation`（`K/world/kart-presentation-view.ts:230-242`）；双重氮气切换时 `enterDualUse()` 强制进 4（`K/timeattack/stage-update.ts:301-303`；`K/app/race-services.ts:88-90`；`K/generated/library.js:6564-6566`） | 缩减状态机（`R/env/kart-animation.mjs:35-104`），常量硬编码（`:29-32`），无 `enterDualUse` | 按代码推演**不会**改倍率：倍率只看"槽 ∈ {2,4,5,6} 且 state ≠ 2"（`K/driving/continuous-motion.ts:166-172`），而 state 10 期间 headless 停在槽 2、浏览器被强制到 4→5，两者都在集合内。但若资产常量与硬编码不同，700 ms / 666 ms 的边界会变 |
| F8 动画时间基准 | `trunc(presentationClockMs)`，由墙钟帧时间累加（`K/timeattack/stage-update.ts:92,132`） | `this.nowMs`（`R/env/env.mjs:586`） | 确定性驱动下等价；真实游戏里暂停/掉帧时两者不同 |
| F9 赛道每帧更新 | `updateMovingRoads`（`K/timeattack/stage-update.ts:93`）、`updateObstacles`/`registerObstaclePair`/`commitObstacleSnapshot`、`updateEvents`/`registerEventPairs`/`commitEventSnapshot`（`K/vehicle/normal-race-coordinator.ts:74-83`） | 都不调用 | 推测**不会**：`R/env/world.mjs:140-143` 给的 `renderScene` 没有 `clientWorldElements`，若赛道有移动路面或障碍动画器，`create-track-world.ts:172-190` 会在加载时抛错；既然能加载，本赛道没有。事件（`data.eventRuntimes`）无法从静态代码确认 |
| F10 轨道落地 | `completeRailContactLanding`（`K/vehicle/normal-race-coordinator.ts:100-104`；`K/world/route-state.ts:310-350`）和 warpnext 落地（`:95-99`） | 不调用，只有 `runOuterRoutePass`（`R/env/env.mjs:531-532`） | 若本赛道有 rail 段且车碰到轨道，**会**改 route/圈数。`R/env/env.mjs:283` 的出生点避让说明代码作者认为存在 rail/other 段；实际有没有未验证 |
| F11 自动复位 | y < −5 复位（`K/timeattack/automatic-reset.ts:50-62`）、轨道复位请求（`K/timeattack/driving-loop.ts:124,144-146`）、按住键低速 2 s 复位（`K/timeattack/automatic-reset.ts:85-95`）、手动 reset 键（`K/timeattack/driving-input-bridge.ts:196-200`） | 全部改成终止：off-track / airborne / stalled / timeout（`R/env/env.mjs:622-646`） | 会改最优策略的边界：线上出界是"扣时间后继续"，headless 是"失败" |
| F12 完赛判定 | 帧首用上一帧 route（`K/timeattack/driving-loop.ts:102-110`） | 每个 4 ms 更新开头用上一帧 route（`R/env/env.mjs:520-524`） | 一致 |
| F13 库存转换 | 每帧 `updateModeInventory`，在 coordinator 之后、动画之前（`K/timeattack/driving-loop.ts:151`） | 每 4 ms，同样顺序（`R/env/env.mjs:574,586`） | 一致 |
| F14 车辆构造 | `new AL(params, shape, booster !== 0, speed === 4)`（`K/timeattack/race-asset-builder.ts:274-279`） | `new AL(tuning, dimensions)`（`R/env/world.mjs:150`） | 默认选项下一致 |
| F15 调校来源 | catalog → 车库 → 速度档 → `jt0`（见 2.1） | 冻结的 JSON（`R/env/world.mjs:145-150`） | 玩家有改装/强化/飞宠/非标准速时**会** |
| F16 数学库 | 原生 `Math.exp` / `Math.atan2` | 换成 fdlibm 移植（`R/env/world.mjs:9`；`R/env/deterministic-math.mjs:189-197`） | 浏览器不加同一补丁时末位不同；`Math.exp` 用于转向衰减（`K/driving/steering-tires.ts:106`） |
| F17 训练出生槽位 | 影子占用决定（`K/timeattack/start-grid.ts:54-74`；`K/generated/timeattack.js:1256-1259`） | `reset` 只看 `spawn.startSlot`，否则 `DEFAULT_START_SLOT`（默认 1）（`R/env/env.mjs:388,33-37`）；而 `sampleSpawn` 给起步出生只写了 `lane`（`R/env/env.mjs:252-254`） | **训练里的 `KART_SPAWN_START_SLOT`（`R/env/env.mjs:109-112,252`）是死参数**：训练起步永远在 `DEFAULT_START_SLOT`（默认 1），评测若用 slot 0（`R/env/env.mjs:30-32`）就是分布外。评测经 worker 传 spawn 时 `startSlot` 才有值（`R/env/worker.mjs:174`） |
| F18 中段出生 | 无对应 | 手工摆位 + 直接写 routeStates + 设定速度/气槽（`R/env/env.mjs:402-452`） | 训练分布与真实比赛不同（无法恢复进行中的氮气/漂移，`R/env/env.mjs:97-100`） |
| F19 tachometer | forward-up / reverse-down 时 `tachometer.resetMode`（`K/timeattack/driving-input-bridge.ts:191,194,225-232`）；库存转换时 `refreshTachometer`（`K/timeattack/driving-loop.ts:152`） | 不调用 | 不会（渲染侧；`K/driving/tachometer.ts:150-160` 的一次性标记不回流物理） |
| F20 一次性输出的消费 | 每帧 consume 碰撞/冲击/特效请求（`K/timeattack/stage-update.ts:202,235-247,320-326`） | 不消费 | 不会（都是输出） |

---

## 4. 观测盲点：引擎在用、但 88 维观测里没有的运行时字段

观测布局见 `R/env/observation.mjs:6-20,177-219`。88 = 30 + 13（上一动作）+ 35（前瞻）+ 7（墙射线）+ 3（路面探针）（`R/env/observation.mjs:50-52`）。

已在内：`displaySpeedKmh`、`localForward/Right/UpSpeed`、绕 up 的角速度、`state.drifting`、`state.driftDirection`、`mainGaugeRatio()`（= min(cap, committed + pending) / cap，`K/driving/collision-gauges.ts:85-89`）、`state.nitro`、`physicsState ∈ {1,3,4}`、`stateRemainingMs`（仅 1/3/4）、`driftLifecycleB50`、`instantGauge`、`instantAccelerationActive`、`chargerPendingUses`、`chargerActive`、`wheels.grounded`、路面类型。

**默认配置下最要紧的三个：**

1. `physicsState === 10`（双重氮气阶段）。观测只在 `KART_OBS_DUAL=1` 时才覆盖它（`R/env/observation.mjs:198-201`）。默认情况下，每瓶氮气有 70%（933→3112 ms）观测显示"没在加速、剩余 0"，而实际倍率更高（`K/driving/continuous-motion.ts:177-179`）。worker 的帧头另外带了 `boostState` 字节（`R/env/worker.mjs:122-126`），但它不在策略输入里。
2. `animationSlot`。它决定氮气/起步喷/双重用的是 1.85974 还是 1.534（`K/driving/continuous-motion.ts:166-172`；槽位表 `K/vehicle/kart-runtime-state.ts:57`）。一辆车从槽 0/3 开始加速时，前 700 ms 只有 1.534，之后才 1.85974（`R/env/kart-animation.mjs:63-64,74-80`）。策略看不到这个隐藏状态。
3. `steeringEnvelope` / `steeringAngle`。油门按着时转向角被包络限速（`K/driving/steering-tires.ts:107-112`），实际作用在轮胎上的是 `steeringAngle`（`:112,229-234,267-271`），观测里只有上一动作的 one-hot。

**其余（按控制相关性分组）：**

| 字段 | 引擎用途 |
|---|---|
| `physicsState` 的其它取值：2（小喷进行中）、18、13..16 | `K/driving/drift-gauge.ts:80-85`；`K/driving/steering-tires.ts:141`；`K/driving/motion-state.ts:30-33`；`K/driving/booster-state.ts:67` |
| `driftLifecycleB44`（小喷剩余时间） | `K/driving/drift-gauge.ts:80-85`；`K/driving/steering-tires.ts:137-143`（默认只给 B50 窗口；`KART_OBS_DUAL` 给 max） |
| `dualBoosterMode` / `dualBoosterState` / `dualReadyRemainingMs` / `dualActiveSpeedLocked` | `K/driving/booster-state.ts:122-215` |
| `triggerPhase` / `triggerTimer` / `activeDrift` / `driftDecay` / `oneSubstepDrift` / `delayedDriftRequest` / `driftTailLatch` / `triggerRawSteer` | `K/driving/steering-tires.ts:120-180,286-292,319-323`；`K/driving/frame-pipeline.ts:139-146,199-203`；`K/driving/vehicle-commands.ts:84-93` |
| `driftGaugeWindow` / `driftGaugeElapsed` / `pendingGauge`（与 committed 分开）/ `lastCommittedPending` | `K/driving/drift-gauge.ts:34-71`；`K/driving/steering-tires.ts:162-166,279`；`K/driving/contact-preparation.ts:93` |
| `tireEnvelope` / `tireEnvelopeRate` / `tireTransient` / `roadTransient` | `K/driving/steering-tires.ts:129,150-151,174-251`；`K/driving/vehicle-commands.ts:494-504` |
| `forwardOneShot` | `K/driving/vehicle-commands.ts:113`；`K/driving/steering-tires.ts:134`（滑行路面触发小喷） |
| `reverseAccumulator`（倒车 0.2 s 延迟） | `K/driving/continuous-motion.ts:200-226` |
| `speedSlots` 内容 / `speedSlotDisabled` / `speedSlotReorderedAtMs` | `K/driving/booster-state.ts:64-90`；`K/driving/tachometer.ts:71-96` |
| `tachometerIncGauge`（速度集气是否生效） | `K/driving/contact-preparation.ts:83-95`；`K/driving/motion-state.ts:62-79` |
| `chargerBoosterUses` / `chargerActivations` / `chargerExpiryMs`（充能剩余时间） | `K/driving/booster-state.ts:93-119` |
| `instantWallCollisionAnchorMs` / `instantWallCooldownAnchorMs` / `instantWallPreSpeedKmh` | `K/driving/collision-gauges.ts:113-149` |
| `wallCollisionAnchorMs` / `wallCollisionPreSpeedKmh` / `resetRefillAnchorMs` / `resetRefillRemaining` / `resetRefillInitial` | `K/driving/collision-gauges.ts:152-226` |
| `motionMode` 与全部 rail 计时器/标量（`railCaptureTimeout, railCaptureDelay, railEntryTimerA/B, railReturnTimer, railBadGeometryTimer, railScalar0-2, railConfig, railFrame, railPoint, railDriftBoostPending`） | `K/driving/frame-pipeline.ts:102-118`；`K/driving/rail-transitions.ts`；`K/driving/rail-capture.ts`；`K/driving/rail-dynamics.ts` |
| `raceMotionLocked` / `pressProtected1C0` / `driveSteeringSuppressed` / `fullPhysicsBypass` / `interactionActive` / `automaticResetInteractionActive` / `pressState` / `obstacleSuppressionRemainingMs` / `obstacleSuppressionLatch` / `automaticReset*Time` | `K/driving/continuous-motion.ts:157,204`；`K/driving/frame-pipeline.ts:137,147,167-168`；`K/driving/automatic-reset.ts`；`K/driving/visual-scale.ts:56-63` |
| `driveScale` / `liveForwardAccel` / `liveDragFactor` / `dragScale` / `catchupDragScale` / `catchupSteeringScale` / `steeringExponentialScale` / `draftAccelerationScale` / `chargerDurationScale` / `gravityDivisor` | `K/driving/continuous-motion.ts:160-161,176,262-264`；`K/driving/steering-tires.ts:103-105`；`K/driving/initial-state.ts:245-259`；`K/driving/contact-preparation.ts:98-102`（跳跃路面改成 6000 / 0.5） |
| `gravity` 向量、`specialNormal`、`mrContact`、`hwContact`、`contactWorking`、`contactRisingEdge`、`freeOrientationLatch`、`roadCooldown` | `K/driving/surface-forces.ts:121,140,145`；`K/driving/special-road.ts:120-168`；`K/driving/wheel-probe.ts:100-187`；`K/driving/road-consumers.ts:135-164` |
| `currentUpdateMs`（绝对时间） | 观测里只有圈进度和起步窗口；所有按时间的窗口（撞墙 500 ms、冷却、复位补给）都看不到剩余时间 |
| `body.angularVelocity` 的 x/z 分量（只有 yaw rate 在观测里） | `K/driving/steering-tires.ts:125-126` |
| 车身俯仰/侧倾、四轮压缩、`wheels.averageNormal`、`wheels.surfaceVelocity`、`wheels.railContactDescriptor`、`wheels.obstacleRayHit` | `K/driving/wheel-probe.ts`；`K/driving/contact-preparation.ts:57-72` |
| 累加器内部：`rawDriftHeld` / `derivedDriftHeld` / `driftStartedThisHold` / `actionMarkerWord` | `K/input/driving-input.ts:55-69,112-123` |
| route 段索引、段 surface、到下一个 gate 的距离 | `K/world/route-state.ts:82-181` |

`KART_OBS_EXTRA=1` 追加的 4 列（state 10 剩余、state 2 剩余、超出上限的漂移气、`driftGaugeWindow`）正是上面第 1、2 组的一部分（`R/env/observation.mjs:36-43,304-314`）。

---

## 5. 未决问题（代码层面无法确定）

1. `village_R01` 是否有 rail / warpnext / 事件段。F10 的缺口只有在车实际碰到 rail 时才显现；需要跑一次赛道数据才能确认。
2. `kartEffects.setState` 在 1587 进入 state 10 时是否返回 true（取决于该车资产里是否有 family = "booster" 的 `boosterDual` 特效实例，`K/vehicle/kart-booster-effects.ts:334-348`）。按 3.3-F7 的推演，两种结果对加速倍率没有差别，只影响槽位数值。
3. `R/env/kart-animation.mjs:29-32` 的 700 / 120 / 666 是注释里写"从线上浏览器读到的"，其真值在车辆 param 文件与动画 clip 里（`K/generated/vehicle.js:2959-2962`；`K/generated/library.js:6579-6590`），本次没有解码资源包核对。
4. ~~F2 的 4 ms 缺口~~（2026-12-11 已核对：不存在，见 3.3-F2 的更正）。
5. 真实游戏（非确定性驱动）里，16 ms 决策落到 1–9 ms 的帧边界上，动作生效时刻有 0–9 ms 的抖动。headless 的"决策在 4 ms 网格上即时生效"对应的是确定性驱动，不是游戏本身。
6. 玩家的"氮气无缝"与"自动双重氮气"是持久化选项（`K/input/touch-driving-controls.ts:66-72`；`K/generated/world.js:3994-3996`）。基准成绩是在哪个设置下录的不在代码里。
7. 捕获 JSON 标注的 `kart_/zenithXUN/param@cn.xml` 没有在仓库里以可读形式存在，visual 字段与动画常量无法离线核对。
