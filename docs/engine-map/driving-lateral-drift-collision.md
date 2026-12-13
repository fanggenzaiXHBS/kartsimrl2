# 横向动力学 / 漂移模型 / 碰撞处理 —— 引擎代码地图

只读研究产物。目标：让 PPO 策略（KartSimRL2）能精确知道"按键 → 引擎状态 → 横向力/偏航/集气/小喷/碰撞"的每一条路径。

## 0. 约定

**路径基准**：下文 `xxx.ts:N` 一律指 `../KartSim/client/src/` 下的文件（例如 `driving/steering-tires.ts:145`）。环境文件写作 `env/xxx.mjs:N`，指 `./env/`。车辆参数写作 `cfg:N`，指 `./data/vehicle-config-1587.json`（疾影迅 #1587，国服标准速度，原厂调校；由 `env/world.mjs:145-155` 载入）。

**没有运行游戏**。所有"推导值"都是把代码里的常数代入公式手算出来的稳态/瞬态值，不是游戏内实测；凡是实测数字都注明来源文件。

**符号**

| 符号 | 含义 | 出处 |
|---|---|---|
| `rawSteer` | 左键 = +1，右键 = −1，两键都按 = 后按的那个 | `input/driving-input.ts:147-166` |
| `steer` | `rawSteer × (steeringInverted ? −1 : 1)`；计时赛里 `invertSteering=false` | `driving/steering-tires.ts:99-100`；`input/driving-input.ts:64,116-118` |
| `body.right` | **左键方向那一侧**（观测代码注释直接叫 "the native left-hand side vector"） | `env/observation.mjs:240` |
| `ω_y` | `body.angularVelocity.y`；`ω_y > 0` = 车头转向 `body.right` = 左 | `driving/steering-tires.ts:125`；`driving/orientation-integration.ts:50-73` |
| `v_f`, `v_r` | `localForwardSpeed`, `localRightSpeed` = 速度在车身前向/右向上的投影；每个子步开头重算 | `driving/contact-preparation.ts:68-71` |
| `groundSpeed` | `sqrt(v_f² + v_r²)`（车身平面内） | `driving/steering-tires.ts:96-97` |
| `bodySpeed` | `|v|`（三维） | `driving/contact-preparation.ts:71` |
| `sinβ` | `lateralRatio = v_r / groundSpeed`；车头指向弯内时 `v_r` 与转向反号（左弯 `v_r < 0`） | `driving/steering-tires.ts:127` |
| 显示速度 | `cachedDisplaySpeedKmh = |v| × 3.6`，每帧末更新一次 | `driving/collision-gauges.ts:229-238`；`driving/frame-update.ts:111` |

**单位**：力 N，质量 kg（100），加速度 m/s²，速度 m/s，距离 m，时间 s。物理子步固定 0.002 s（`driving/frame-pipeline.ts:75,97-98`）。

**#1587 关键常数**（全部来自 `cfg`）

| 参数 | 值 | 行 |
|---|---|---|
| `mass` | 100 | cfg:15 |
| `massGravityForce` = mass × 9.8 | 980 | `driving/initial-state.ts:264` |
| `forwardAccel`（`liveForwardAccel`） | 2304 | cfg:21；`driving/initial-state.ts:246` |
| `backwardAccel` | 1825 | cfg:22 |
| `gripBrake` / `slipBrake` | 2070 / 1415 | cfg:23-24 |
| `airFriction` | 3 | cfg:19 |
| `dragFactor`（`liveDragFactor`） | 0.663 | cfg:20；`driving/initial-state.ts:247` |
| `maxSteerDeg` | 10 → `maxSteerRadians` = f32(π×10/180) = 0.1745329 | cfg:25；`driving/steering-tires.ts:101` |
| `steerConstraint` | 25.468 | cfg:26 |
| `frontGripFactor` / `rearGripFactor` | 5 / 5 | cfg:27-28 |
| `driftTrigFactor` / `driftTrigTime` / `driftSlipFactor` | 0.2 / 0.2 / 0.2 | cfg:29-31 |
| `driftEscapeForce` | 4916 | cfg:32 |
| `cornerDrawFactor` | 0.253 | cfg:33 |
| `driftLeanFactor` / `steerLeanFactor` | 0.06 / 0.01 | cfg:34-35 |
| `driftMaxGauge` | 3860 | cfg:36 |
| `driftGaguePreservePercent` | 0.7 | cfg:37 |
| `wallCollGaugeCooldownTime` / `wallCollGaugeMaxVelLoss` | 3000 ms / 200 km/h | cfg:38-39 |
| `wallCollGaugeMinVelBound` / `wallCollGaugeMinVelLoss` | 200 km/h / 50 km/h | cfg:51-52 |
| `chargeInstAccelGaugeByGrip` / `ByBoost` / `ByBoostAdded` | 0.07 / 0.02 / 0.03 | cfg:41,40,43 |
| `chargeInstAccelGaugeByWall` / `ByWallAdded` | 0.15 / 0.09 | cfg:42,44 |
| `instAccelFactor` | 1.19 | cfg:45 |
| `instAccelGaugeLength` / `MinUsable` / `MinVelBound` / `MinVelLoss` / `CooldownTime` | 2000 / 400 / 0 km/h / 50 km/h / 3000 ms | cfg:46-50 |
| `normalBoosterTime` | 3112 ms | cfg:53 |
| `startBoosterTimeSpeed` / `startForwardAccelSpeed` | 1400 ms / 3955.5559 N | cfg:55-56 |
| `transAccelFactor` / `boostAccelFactor` | 1.85974 / 1.534 | cfg:57-58 |
| `driftBoostMulAccelFactor` / `driftBoostTick` | 1.42 / 500 ms | cfg:59-60 |
| `chargeBoostBySpeed` / `Added` | 350 / 350 | cfg:62-63 |
| `driftGaugeFactor` | 2 | cfg:64 |
| `motorcycleType` | false | cfg:65 |
| `speedSlotCapacity` | 2 | cfg:66 |
| `autoChargeLowSpeed` | 120 km/h | cfg:67 |
| `driftGaugeReset` | true | cfg:68 |
| `wheelPosition` | 0.8 | cfg:69 |
| `chargerEnabled` / `chargerSystemBoosterUseCount` / `chargerSystemUseTime` | true / 5 / 3750 ms | cfg:7-9；`driving/physics-parameters.ts:95` |
| `dualBoosterEnabled` / `dualBoosterTickMin` / `Max` / `dualMulAccelFactor` / `dualTransLowSpeed` | true / 20 / 30 / 1.07 / 100 km/h | cfg:10-14；`driving/physics-parameters.ts:98` |
| 碰撞箱半宽 / 半长 / 高 | 0.720975 / 0.969122 / 1 | cfg:81-85 |

`steeringExponentialScale = catchupSteeringScale = driveScale = dragScale = catchupDragScale = draftAccelerationScale = 1`（`driving/initial-state.ts:245,253-257`）。`speedRaceMode` 在无头环境里是 `undefined`（`env/world.mjs:150` 只传 tuning 和 dimensions），所以所有 `speedRaceMode?.kind === "grip"` 判断都是 false、`!== "grip"` 都是 true。`itemMode=false`（`generated/driving.js:280`），`itemEffects` 未创建（`driving/construct-vehicle.ts:71-72,102` 只在 `kind === "item"` 时安装）。

---

## 1. 调用顺序（必须先理解时序）

### 1.1 帧

`vehicle.update(nowMs, input, track)` → `advanceVehicleFrame`（`generated/driving.js:107` → `driving/frame-update.ts:56-118`）。

- 参数是**绝对毫秒时间**，不是增量：`clock.advance(nowMs)` 算出 `elapsedMs = min(now − last, 500)`（`last === 0` 或 `now ≤ last` 时为 0），再切成 ≤2 ms 的片（`vehicle/frame-clock.ts:33-43`）。环境每 4 ms 调一次 → 恒为 2 个 2 ms 子步（`env/env.mjs:23,502-515`）。
- 每帧开头：`collisionMotionHit/Strength` 清零（`driving/frame-update.ts:70-73`）、事件重力、`updateInstantWallCharge(nowMs)`（`:74-75`）。
- 每个子步 `stepSubstep(seconds, input, track)`（`:96-104`）。
- 每帧结尾（只一次，不按子步）：充能器到期、显示速度缓存、双重增压状态机、组队气槽、墙撞主气槽结算、表现层同步（`:110-116`）。

### 1.2 子步（`driving/frame-pipeline.ts:90-204`）

| 顺序 | 动作 | 行 |
|---|---|---|
| 1 | 状态计时器（`stateRemainingMs`）、漂移窗口计时器（B50/B44） | 106-107 |
| 2 | 特殊路面扫描（MR/HW；普通路面上只把 `mrContact/hwContact` 置 false、重力重置为 −58.8） | 112；`driving/special-road.ts:115-124` |
| 3 | `rebuildBodyState`：清力/力矩，重算 `v_f, v_r, bodySpeed` | 113；`driving/contact-preparation.ts:57-72` |
| 4 | 四轮射线探测（接地、路面描述符、悬挂压缩） | 114；`driving/wheel-probe.ts:94-188` |
| 5 | 悬挂力 + 重力 | 136；`driving/surface-forces.ts:63-133` |
| 6 | **纵向力**（驱动/加速/制动） | 137-138；`driving/continuous-motion.ts:146-238` |
| 7 | `delayedDriftRequest` 兑现（落地后才开始的漂移） | 139-146 |
| 8 | **转向与轮胎** | 147-148；`driving/steering-tires.ts:88-324` |
| 9 | 路面命令、充能路面 | 150-151 |
| 10 | 速度充能资格 `tachometerIncGauge`、空气/地面阻力 | 160-161 |
| 11 | 速度积分（半隐式欧拉，f32） | 174；`driving/continuous-motion.ts:273-309` |
| 12 | 瞬间加速气槽、**漂移集气**、速度集气、复位退气 | 175-178 |
| 13 | 主碰撞 → 自动复位计时 → 障碍碰撞 → 事件 → 轮子补救 → slip 对齐 → 姿态积分 → 碰撞气槽窗口 | 183-196 |
| 14 | `state.drifting = activeDrift || driftDecay > 0 || oneSubstepDrift` | 199-203 |

关键时序结论：**纵向力在轮胎之前**。`oneSubstepDrift` 由第 8 步置位，要到**下一个子步**的第 6 步才被驱动力读到（`driving/continuous-motion.ts:187`）。即"侧滑逃逸力"比侧滑判定晚 2 ms。

不接地且非 MR/HW、非轨道时走空中分支：`activeDrift / oneSubstepDrift / triggerPhase` 全部清 false，`steeringEnvelope = 0`，`driftDecay` **不动**，集气窗口**不 commit**（`driving/frame-pipeline.ts:152-158`）。

---

## 2. 漂移模型

### 2.1 状态变量总表

| 变量 | 含义 | 置位 | 清零 |
|---|---|---|---|
| `activeDrift` | 漂移键"生效中" | `drift-start` 命令且 `driftDecay ≤ 0`（`driving/vehicle-commands.ts:86-91`）；落地兑现（`driving/frame-pipeline.ts:141-145`） | `drift-stop`（`driving/vehicle-commands.ts:94-98` → `stopVehicleDrift` `:494-504`）；`groundSpeed ≤ 5`（`driving/steering-tires.ts:286`）；腾空（`driving/frame-pipeline.ts:154`）；`hardCancelControls`（`driving/vehicle-commands.ts:476-482`） |
| `triggerPhase` | 0.2 s 触发阶段 | 与 `activeDrift` 同时（`driving/vehicle-commands.ts:88`） | 触发计时器到时（`driving/steering-tires.ts:159-161`）；`groundSpeed ≤ 5`（`:289`）；腾空（`driving/frame-pipeline.ts:156`）；`hardCancelControls` |
| `triggerTimer` | 触发阶段倒计时 | 首个触发子步 = `driftTrigTime` = 0.2 s（`driving/steering-tires.ts:168-169`） | 每子步 −0.002，到 ≤0 归零（`:157-161`）；`groundSpeed ≤ 5`（`:287`） |
| `triggerRawSteer` | 触发首个子步的 `rawSteer` | `driving/steering-tires.ts:171` | 随 runtime 重置；**只被摩托车分支使用**（`:173-176, 239-241`），1587 用不到 |
| `driftDecay` | 滑移尾段计时（也是新漂移的锁） | 触发首个子步 = `triggerTimer × 2` = 0.4 s（`driving/steering-tires.ts:170`） | **只在滑移分支里**每子步 −0.002（`:245`），触发阶段不减；`groundSpeed ≤ 5` 归零（`:288`） |
| `oneSubstepDrift` | "真实侧滑"标志（逃逸力开关） | 每个轮胎子步开头先清 false（`:122`），再在 `!activeDrift && !triggerPhase && |v_r| > 1.2|v_f| && groundSpeed > 15` 时置 true（`:145-147`） | 下一次轮胎调用开头（`:122`）；腾空（`driving/frame-pipeline.ts:155`） |
| `driftTailLatch` | 小喷窗口的"许可" | `drift-start` 时 `v_f > 0`（`driving/vehicle-commands.ts:89`；`driving/frame-pipeline.ts:144`） | `groundSpeed ≤ 5`（`driving/steering-tires.ts:290`）；开窗时 `v_f ≤ 0`（`:321`）；轨道收尾（`driving/rail-dynamics.ts:199`）；`preserve == 0` 的碰撞（`driving/drift-gauge.ts:96`，本车为 0.7 不触发）；reset |
| `driftGaugeWindow` | 集气窗口 | 触发计时器到时且窗口未开（`driving/steering-tires.ts:162-166`，同时 `driftGaugeElapsed = 0`、`pendingGauge = 0`）；轨道模式 2（`driving/rail-dynamics.ts:172-176`） | `commitDriftCharge`（`driving/drift-gauge.ts:66`），调用点：普通转向分支（`driving/steering-tires.ts:279`）、`groundSpeed ≤ 5`（`:292`）、轨道 2→3（`driving/rail-dynamics.ts:184`）、非立即复位（`driving/reset-runtime.ts:117`） |
| `driftGaugeElapsed` | 集气窗口已开时长 | 随窗口打开归零 | 每子步 +seconds（`driving/drift-gauge.ts:47`）；commit 归零（`:67`）。**与速度充能共用同一个计时器**（`driving/motion-state.ts:69`） |
| `pendingGauge` | 未 commit 的漂移气 | 窗口内累加（`driving/drift-gauge.ts:57`） | 窗口打开时清零（`driving/steering-tires.ts:165`）；commit 清零（`driving/drift-gauge.ts:70`）；撞墙 ×0.7 或 ×100（`:102-104`） |
| `driftLifecycleB50` | 小喷窗口剩余 | 滑移结束的那个子步 = 0.5 s（`driving/steering-tires.ts:319-323`） | 每子步 −seconds（`driving/drift-gauge.ts:76-79`）；被 `forward-down` 消耗（`driving/vehicle-commands.ts:140`） |
| `driftLifecycleB44` | 小喷（状态 2）剩余 | `forward-down` 命中 B50 时 = `driftBoostTick/1000` = 0.5 s（`driving/vehicle-commands.ts:141-142`）；slip/dirt 路面（`driving/steering-tires.ts:140`） | 每子步 −seconds，到 ≤0 时若 `physicsState === 2` 则回 0（`driving/drift-gauge.ts:80-86`） |
| `tireTransient` | 摩托车倾角瞬态 | 仅摩托车分支（`driving/steering-tires.ts:173-176, 239-241`） | 普通转向每子步 ±0.002、近停 ±0.004（`:248-251, 282-285`）。**1587 恒为 0，对物理无影响** |
| `tireEnvelope` / `tireEnvelopeRate` | 泥地漂移的抓地恢复包络 | 仅 `road === 1`（dirt）分支（`:184-192, 204-206`）；触发阶段清零（`:150-151`） | 本赛道无 dirt，恒 0 |
| `roadTransient` | 泥地松开漂移键后的滑移尾段 | `stopVehicleDrift` 且路面为 dirt：`10 × (bodySpeed/120)²` s（`driving/vehicle-commands.ts:497-501`） | 仅在 dirt 分支递减（`driving/steering-tires.ts:217`）。**本赛道恒 0**，但它是 commit 条件之一 |
| `steeringEnvelope` | 转向角包络 | 见 3.2 | 碰撞（`driving/track-collision.ts:143,266`）；腾空（`driving/frame-pipeline.ts:157`） |
| `steeringAngle` | 本子步实际转向角（已含速度衰减与包络） | `driving/steering-tires.ts:102-112` | — |
| `physicsState` | 0 常态 / 1 起步喷 / 2 小喷 / 3 普通氮气 / 4 组队氮气 / 10 双重 / 13-16 路面动作 | 见各节 | 计时器到时（`driving/motion-state.ts:44-59`）；`forward-up`（`driving/vehicle-commands.ts:122-127`）；B44 到期（`driving/drift-gauge.ts:80-86`） |

### 2.2 漂移如何开始

**输入层**（`input/driving-input.ts:205-215`）：`drift-start` 只在"漂移键按着 **且** `rawSteer ≠ 0` **且** 本次按住期间还没起过漂移"时发出，发出者是漂移键或方向键的**按下事件**。所以

- 先按漂移、后按方向 → 在按方向那一刻起漂，方向 = 该方向键；
- 先按方向、再按漂移 → 立刻起漂；
- 按住漂移不松手 → `driftStartedThisHold` 一直是 true，**再按方向键不会重新起漂**（`:207`）；必须松开漂移键再按。
- **任何方向键的松开事件**（包括"左右都按 → 只剩一边"）都会发 `drift-stop`（`:213-214`），即**方向键一松，漂移就结束**，哪怕漂移键还按着。左右换向（松开一边再按另一边）同样先发 `drift-stop`，且随后的按下不会重新起漂。

环境里的事件顺序是"先全部松开（漂移→油门→倒车→左→右），再全部按下（油门→倒车→左→右→漂移）"（`env/action.mjs:70-81`），与浏览器的真实按键顺序在 16 ms 决策粒度上等价。

**物理层**（`driving/vehicle-commands.ts:84-93`）：

1. `speedRaceMode.kind === "grip"` 直接返回（不适用）。
2. **`driftDecay ≤ 0` 才接受**。`driftDecay` 在上一次触发开始时置 0.4，触发阶段（0.2 s）不减，之后在滑移分支里减 0.4 s，所以**上一次起漂后 0.6 s 内的新 `drift-start` 一律被丢弃**（命令被吞，不缓存），只有 `state.driftDirection` 仍被写入（`:92`）。
3. 接受则 `activeDrift = true`、`triggerPhase = true`、`driftTailLatch = v_f > 0`；若此刻 `contactWorking` 为 false（腾空）则只挂 `delayedDriftRequest`，落地后的子步再兑现（`driving/frame-pipeline.ts:139-146`，兑现时同样要 `driftDecay ≤ 0`，否则丢弃）。

### 2.3 触发阶段（0.2 s，`driving/steering-tires.ts:149-176`）

每个子步：

- `tireEnvelope = tireEnvelopeRate = 0`，**`frontGrip = 0`**（前轮完全没有侧向力）。
- `rearGrip = −massGravityForce × frontGripFactor × (steer × maxSteerRadians) × driftTrigFactor` = −980 × 5 × 0.1745329 × 0.2 × steer = **−171.0423·steer N**（`:153-154`）。总侧向力沿 `body.right`（`:308-314`），偏航力矩 `0.5·frontGrip − 0.5·rearGrip` = **+85.5211·steer N·m**（`:304, 315`）。
- 偏航角加速度 = 力矩 × 12/mass = **10.2625·steer rad/s²**（`driving/continuous-motion.ts:282, 298-307`），角阻尼 −airFriction × ω × 12/mass = −0.36·ω。**触发阶段没有轮胎偏航阻尼**（前轮抓地为 0）。
- 计时：首个子步 `triggerTimer = 0.2`、`driftDecay = 0.4`、`triggerRawSteer = rawSteer`（`:168-172`）；之后每子步 −0.002，第 100 个子步到时 → `triggerTimer = 0`、`triggerPhase = false`，**并且此刻才打开集气窗口**（`driftGaugeWindow = true, driftGaugeElapsed = 0, pendingGauge = 0`，`:162-166`）。

推导值（steer 全程按住、0.2 s）：ω(0.2 s) = 10.2625/0.36 × (1 − e^{−0.072}) = **1.980 rad/s（113.5°/s）**，航向改变 **0.2004 rad（11.48°）**，横向速度只增加 171.04/100 × 0.2 = **0.342 m/s**。即触发阶段基本是"原地把车头拧进弯里 11.5°"，速度方向几乎不变，**这 0.2 s 没有任何集气**。

触发阶段用的是**当前**的 `steer`（不是锁定值）：中途松开方向键 → `drift-stop` 把 `activeDrift` 置 false，但 **`triggerPhase` 不受影响，计时照走**（`stopVehicleDrift` 只清 `activeDrift` 和 `delayedDriftRequest`，`driving/vehicle-commands.ts:502-503`）。所以**漂移键只按 1 个决策（16 ms）也会跑完 0.2 s 触发阶段、照常打开集气窗口、然后进入 0.4 s 尾段**。这是本引擎最容易忽略的 quirk 之一。

### 2.4 滑移分支（`driving/steering-tires.ts:177-245`）

进入条件：`activeDrift || driftDecay > 0 || oneSubstepDrift || roadTransient > 0`（`:177-178`），且不在触发阶段、`groundSpeed > 5`。普通路面上有三个子分支：

**(a) 按住漂移键（`activeDrift`，`:218-227`）**

```
frontGrip = 980 × ( steer·0.1745329·dir − sinβ − frontYaw )      [N]
rearGrip  = 980 × ( −sinβ + rearYaw )                            [N]
frontYaw = rearYaw = ω_y × 0.5 / groundSpeed                     [:125-126]
```
（`gravityForce × frontGripFactor × driftSlipFactor` = 980 × 5 × 0.2 = 980；`TIRE_ROAD_TABLE[1]` 的偏移全是 0、倍率全是 1，`:70-72`。）注意这里用的是**原始 `steer × maxSteerRadians`，不经过速度衰减、也不经过 `steeringEnvelope`**。

**(b) 尾段 / 纯侧滑（`!activeDrift`，`:228-235`）**

```
frontGrip = 980 × ( steeringAngle·dir − sinβ − frontYaw )        [N]
rearGrip  = 980 × ( −sinβ + rearYaw )                            [N]
```
与 (a) 只差转向项：`steeringAngle` 是**经过 exp(−v_f/25.468) 衰减和包络**的值（`:102-112`）。

**(c) 合力**（`:303-316`）

```
totalGrip = frontGrip + rearGrip = 980 × ( δ − 2·sinβ )          δ = 转向项(a: 0.1745329·steer, b: steeringAngle)
force   += body.right × totalGrip          （沿车身右向，不投影到路面）
yawTorque = 0.5 × (frontGrip − rearGrip) = 490 × ( δ − ω_y / groundSpeed )      [N·m]
torque.z −= −(frontGrip + rearGrip) × driftLeanFactor(0.06)        （只影响侧倾）
cornerDrag = 0                                                           （滑移分支没有弯道阻力）
```
滑移分支末尾 `driftDecay = max(driftDecay − seconds, 0)`（`:245`）。

### 2.5 侧滑角与偏航如何演化

偏航（把上面代进 `ω̇ = 0.12·torque − 0.36·ω`）：

- 滑移分支：`ω̇ = 58.8·δ − (58.8/v + 0.36)·ω`；按住漂移键时 `δ = 0.1745329·steer` → **`ω̇ = 10.2625·steer − (58.8/v + 0.36)·ω`**。
- 普通转向：`ω̇ = 294·δ − (294/v + 0.36)·ω`，`δ = 0.1745329·e^{−v_f/25.468}`（见 3.1）。

| v (m/s) | 滑移偏航时间常数 | `steer=1` 的稳态 ω | 普通转向稳态 ω（满舵） |
|---|---|---|---|
| 30 | 0.431 s | 4.42 rad/s | 1.555 |
| 40 | 0.546 s | 5.61 | 1.384 |
| 60 | 0.746 s | 7.66 | 0.925 |
| 80 | 0.913 s | 9.37 | 0.550 |

速度方向（惯性系）：设驱动力 `D` 沿车头（`driving/continuous-motion.ts:152-156, 188-192`），则

```
向心加速度（指向车头一侧） a_c = ( D·|sinβ| + 980·(δ + 2|sinβ|)·cosβ ) / 100
沿速度方向           a_∥ = D·cosβ − 19.6·sin²β − (3 + 0.663·v)·v/100
```

| 状态（D） | β | a_c (m/s²) | a_∥ @60 m/s | 沿速度方向平衡速度 |
|---|---|---|---|---|
| 按住漂移键（2304 N） | 50° | 27.30 | −22.36 | 20.2 m/s (72.7 km/h) |
| 侧滑逃逸（4916 N） | 50.19° | 47.40 | −5.76 | 52.6 m/s (189.3 km/h) |
| 侧滑 + 氮气（4916×1.85974 = 9142.5 N） | 50.19° | 79.87 | +21.30 | 81.9 m/s (295 km/h) |
| 侧滑 + 小喷（4916×1.534×1.42 = 10708.4 N） | 50.19° | 91.90 | +31.33 | 90.5 m/s (325.7 km/h) |
| 侧滑 + 瞬间加速（4916×1.19 = 5850 N） | 50.19° | 54.58 | +0.22 | 60.3 m/s |

所以：**在 216 km/h、50° 侧滑下，按住漂移键每秒掉 80 km/h；松开漂移键（进入逃逸侧滑）只掉 20 km/h，而向心加速度从 2.8 g 升到 4.8 g。** 与 `docs/record-chase-playbook.md:301` 的实测（"grip 过弯只有 20–30 m/s²"）量级一致。

### 2.6 漂移中方向键做什么

- 触发阶段：`±85.52 N·m` 偏航力矩（±10.26 rad/s²）+ `∓171.04 N` 侧向力（朝弯外）。方向键决定车头往哪边拧；松开方向键则该子步起 `rearGrip = 0`。
- 按住漂移键：`frontGrip` 里的 `+980 × 0.1745329·steer` → 侧向力 `171.04·steer N`、偏航力矩 `85.52·steer N·m`。**与车速无关**。顺打（与漂移同向）增大 ω 和侧滑角；反打减小 ω，让侧滑角回落。
- 尾段 / 纯侧滑：同样形式，但用 `steeringAngle`（衰减 + 包络）。60 m/s 时满舵只有 `2450 × 0.016547 = 40.5 N·m`（4.86 rad/s²），约为按住漂移键时的一半；车速越低越大。
- 侧滑角对转向的响应：侧滑角变化率 `β̇ = ω − a_c/v`。60 m/s、50° 逃逸侧滑时 `a_c/v = 0.79 rad/s（45°/s）`；要稳住 50.19° 需要 `ω ≈ 0.79 rad/s` → `steer ≈ 0.103`（约 10% 占空比）。按住漂移键时可用满 `±10.26 rad/s²`；尾段里包络会把同向转向角锁在历史最小值（见 3.2），所以**在侧滑里想加大顺打，要么点一下反打（符号翻转会重置包络），要么松一下油门**。

### 2.7 漂移如何结束

| 结束方式 | 发生什么 | 出处 |
|---|---|---|
| 松开漂移键 | `activeDrift = false`；`triggerPhase` 不变 | `driving/vehicle-commands.ts:94-98, 494-504` |
| 松开任一方向键（漂移键还按着） | 同上（输入层发 `drift-stop`） | `input/driving-input.ts:213-214` |
| `groundSpeed ≤ 5` | `activeDrift / triggerTimer / driftDecay / triggerPhase / driftTailLatch` 全清；**立即 commit 集气** | `driving/steering-tires.ts:286-292` |
| 腾空 | `activeDrift / oneSubstepDrift / triggerPhase` 清；`driftDecay`、集气窗口、latch **保留** | `driving/frame-pipeline.ts:152-158` |
| 轨道捕获 | 收尾时清 `activeDrift / oneSubstepDrift / triggerPhase / delayedDriftRequest / driftTailLatch` | `driving/rail-dynamics.ts:187-200`（本赛道无轨道） |
| `hardCancelControls` | 清 `triggerPhase / oneSubstepDrift`、`state.drifting` | `driving/vehicle-commands.ts:476-482` |
| 非立即复位 | 先 commit 集气 | `driving/reset-runtime.ts:117` |

**松开漂移键本身既不 commit 集气，也不开小喷窗口**（见 2.8、2.9）。

### 2.8 集气窗口（`driftGaugeWindow`）

**打开**：仅在触发计时器到时（起漂后 0.2 s），且此时窗口未开（`driving/steering-tires.ts:162-166`）；打开时 `driftGaugeElapsed = 0`、`pendingGauge = 0`。注意"窗口未开"这个条件：如果在一次尚未结束的侧滑（窗口还开着）里重新起漂，触发到时**不会**重置 `driftGaugeElapsed / pendingGauge`，×3 权重不会重新获得。

**每子步充能**（`driving/drift-gauge.ts:34-58`，在 `driving/frame-pipeline.ts:176` 调用）：

```
前置：!itemMode && kind !== "grip" && (wheels.grounded || 轨道) && driftGaugeWindow && v_f ≥ 0      [:38-40]
charge = v_r² × seconds                                                                        [:45]
driftGaugeElapsed += seconds                                                                   [:47]
elapsed < 0.2 → ×3；< 0.5 → ×1.5；否则 charge / (2 × elapsed)                                   [:49-54]
chargerEnabled && chargerActive → 再 × driftGaugeFactor(2)                                     [:55-56]
pendingGauge += 加权值                                                                          [:57]
```
`driftGaugeElapsed` 与速度充能共用（`driving/motion-state.ts:69`），但速度充能要求 `!driftGaugeWindow`（`driving/contact-preparation.ts:93`），所以两者不会同时推进。

| v_r (m/s) | 0–0.2 s | 0.2–0.5 s | 0.5–1 s | 0.5–2 s | t=1 s 时速率 |
|---|---|---|---|---|---|
| 20 | 240 | 180 | 139 | 277 | 200 /s |
| 30 | 540 | 405 | 312 | 624 | 450 /s |
| 40 | 960 | 720 | 555 | 1109 | 800 /s |

**关闭 = commit**（`driving/drift-gauge.ts:61-71`）：`committedGauge = min(3860, committedGauge + pendingGauge)`；`driftGaugeWindow = false`；`driftGaugeElapsed = 0`；`pendingGauge = 0`。溢出部分直接丢失。commit 只发生在：

1. 普通转向分支：`groundSpeed > 5` 且 `!triggerPhase && !activeDrift && driftDecay ≤ 0 && !oneSubstepDrift && roadTransient ≤ 0`（`driving/steering-tires.ts:246-247, 279`）；
2. `groundSpeed ≤ 5`（`:292`）；
3. 轨道 2→3（`driving/rail-dynamics.ts:184`）；
4. 非立即复位（`driving/reset-runtime.ts:117`）。

即：**松键后先走尾段（`driftDecay` 最多 0.4 s），尾段走完后的第一个子步才 commit；只要侧滑角还 > 50.2°（`oneSubstepDrift` 仍为真），即使 `driftDecay` 已归零也继续滑移分支、继续充能、不 commit。**

### 2.9 小喷窗口 B50（0.5 s）

**唯一置位点**（`driving/steering-tires.ts:319-323`，在函数末尾，不在 `groundSpeed > 5` 之内）：

```
if (driftTailLatch && driftingAtEntry && !activeDrift && !oneSubstepDrift && B50 === 0) {
  driftTailLatch = v_f > 0;
  B50 = 0.5;
}
```
`driftingAtEntry = activeDrift || oneSubstepDrift`（**进入本函数时**的值，`:120-121`），`oneSubstepDrift` 在 `:122` 已被清 false、`:147` 可能重新置位。逐项展开：

- `!activeDrift` 且 `driftingAtEntry` 为真 → 只能是"进入时 `oneSubstepDrift` 为真"（因为函数内部只有 `groundSpeed ≤ 5` 分支会把 `activeDrift` 置 false，而那个分支在 `:290` 已先把 `driftTailLatch` 清成 false，条件必不成立）。
- `oneSubstepDrift` 在进入时为真 = **上一个子步的轮胎阶段判定为真实侧滑**（`!activeDrift && !triggerPhase && |v_r| > 1.2|v_f| && groundSpeed > 15`，`:145-147`）。
- 本子步没有重新置位 = 侧滑条件在这一步失效（侧滑角跌破 50.2°，或 `groundSpeed ≤ 15`，或 `groundSpeed ≤ 5`）。

**结论（精确）**：小喷窗口在"一次真实侧滑结束的那个子步"打开，前提是 `driftTailLatch` 仍为真且 `B50 === 0`。由此：

1. **按住漂移键期间永远不会置 `oneSubstepDrift`（`:145` 要求 `!activeDrift`），所以"按住漂移键的漂移"本身没有逃逸力、也不会开窗**；必须先松开漂移键，让侧滑以 `oneSubstepDrift` 的形式存在，窗口才会在侧滑结束时打开。
2. 松开漂移键时若侧滑角 < 50.2°，尾段里没有 `oneSubstepDrift` → 不开窗，除非之后侧滑角再冲过 50.2° 再回落。
3. `driftTailLatch` 只在起漂时置位、之后几乎不清除（只有 `groundSpeed ≤ 5`、开窗时 `v_f ≤ 0`、轨道、reset），所以**整场比赛第一次起漂之后，任何一次 > 50.2° 的侧滑（包括撞墙甩尾）结束时都会再开一个 0.5 s 小喷窗**，只要此时 `B50 === 0`。这就是"连喷/窗口 hopping"的机制。
4. 开窗的同一子步通常也是 commit 的子步（如果 `driftDecay` 已归零）。

**窗口内按键**：只有 `forward-down` 边沿读 `B50`（`driving/vehicle-commands.ts:112-121`）：

```
B50 > 0 → startDriftInstantBoost:  B50 = 0；B44 = driftBoostTick/1000 = 0.5；physicsState = 2；stateRemainingMs = 0；state.boostTime = 0
```
（`:137-146`）。状态 2 的驱动系数 = `boostAccelFactor × driftBoostMulAccelFactor` = 1.534 × 1.42 = 2.178（状态 2 不走 `transAccelFactor`，`driving/continuous-motion.ts:167-175`），即 2304 × 2.178 = **5018.8 N，持续 0.5 s**（B44 到期回 0，`driving/drift-gauge.ts:80-86`；`stateRemainingMs = 0` 不会让它提前结束，`driving/motion-state.ts:49-53`）。窗口内没有第二次 `forward-down`（`B50` 已归零）；窗口过期后要等下一次侧滑结束才再开。**同一窗口内的再次按下可以刷新 B44**（每次侧滑结束 + 重踩都把 B44 重置为 0.5），所以侧滑结束频率足够高时可以一直待在状态 2。

要触发小喷必须先松油门（产生 `forward-down` 边沿），而 **`forward-up` 会把 `physicsState` 0..12 全部清成 0**（`driving/vehicle-commands.ts:122-127`）——包括正在跑的氮气（3/4）、双重（10）和小喷本身（2）。所以"松油门再重踩"在有加速时会把加速一起取消。

### 2.10 两个窗口里的按键效果一览

| 按键事件 | 集气窗口开着时 | B50 > 0 时 |
|---|---|---|
| `forward-down` | `forwardOneShot = true`（只对 slip/dirt 路面有效，`driving/steering-tires.ts:134-144`、`driving/slip-alignment.ts:26`） | 消耗窗口 → 状态 2，0.5 s |
| `forward-up` | 取消 `physicsState` 0..12 | 无直接作用（但已先取消加速） |
| 漂移键按下（需方向键） | `driftDecay ≤ 0` 才接受 | 同 |
| 漂移键 / 方向键松开 | `activeDrift = false` → 尾段；不 commit、不开窗 | — |
| 方向键 | 按住漂移键：±85.52 N·m；尾段：2450·`steeringAngle` | — |
| 氮气 | 状态 3/4；驱动力 ×1.534 或 ×1.85974 | — |
| 瞬间加速（X） | 驱动力 ×1.19（显示速度 < 200 km/h 时 ×2.38） | — |
| 撞墙 | `pendingGauge × 0.7`（充能器激活时 ×100） | — |

---

## 3. 非漂移（普通转向）轮胎模型

### 3.1 抓地公式（`driving/steering-tires.ts:246-280`）

```
steeringAngle = steer × 0.1745329 × exp( −| v_f / 25.468 × steeringExponentialScale × catchupSteeringScale | )   [:102-106]
frontGrip = 4900 × ( steeringAngle·dir − sinβ − frontYaw )      [N]     [:267-268]
rearGrip  = 4900 × ( −sinβ + rearYaw )                          [N]     [:269-270]
totalGrip = 4900·δ − 9800·sinβ
yawTorque = 2450 × ( δ − ω_y/v )                                [N·m]   [:304]
cornerDrag = −|totalGrip| × 0.253   →  沿 −body.forward 的阻力   [:305-306, 311]
leanTorque = −(frontGrip + rearGrip) × 0.01                     [:272]
```
`dir = v_f > 0 ? 1 : −1`（倒车时转向反号，`:98`）。与滑移分支相比：**刚度是 5 倍（4900 vs 980），但多出 0.253·|totalGrip| 的弯道阻力，且转向角被速度指数衰减。**

`groundSpeed ≤ 5` 的近停分支（`:281-301`）：`frontYaw/rearYaw` 用 `/5`、`lateralRatio = v_r/5`，`groundSpeed < 0.5` 时转向项取 0。

### 3.2 转向角包络（`driving/steering-tires.ts:107-111`）

```
if (input.forward !== 0 && steeringEnvelope × steeringAngle > 0 && |steeringEnvelope| < |steeringAngle|)
    steeringAngle = steeringEnvelope;          // 油门按着、同号、且新角度更大 → 锁在旧值
else
    steeringEnvelope = steeringAngle;          // 否则包络跟随
```

含义：**油门按着且转向方向不变时，转向角只能变小或保持，不能变大**。车减速后自然转向角 `exp(−v_f/25.468)` 会变大，但包络把它锁在减速前的值。解除方式（任选其一，都只需 1 个子步 / 1 个决策）：

1. **松油门**（`input.forward === 0` → 走 else）。代价：没有驱动力；并且 `forward-up` 取消加速状态。
2. **点一下反方向**（符号翻转 → `envelope × steeringAngle < 0` → 走 else，包络变成新角度的全幅值；再翻回来时又走 else）。**不取消加速**，代价是 16 ms 的反向偏航（60 m/s 时约 0.08 rad/s）。
3. 方向键松开再按（`steeringAngle = 0` → 乘积为 0 → 走 else）。
4. 任何有入射速度的碰撞（`driving/track-collision.ts:143`）或腾空（`driving/frame-pipeline.ts:157`）把包络清 0。

`steeringAngle` 随速度表（`steer = ±1`）：

| v_f (m/s) | km/h | δ (rad) | 49·δ (m/s²) |
|---|---|---|---|
| 0 | 0 | 0.174533 | 8.552 |
| 10 | 36 | 0.117856 | 5.775 |
| 20 | 72 | 0.079584 | 3.900 |
| 27.78 | 100 | 0.058635 | 2.873 |
| 40 | 144 | 0.036289 | 1.778 |
| 55.56 | 200 | 0.019699 | 0.965 |
| 60 | 216 | 0.016547 | 0.811 |
| 70 | 252 | 0.011174 | 0.548 |
| 80 | 288 | 0.007545 | 0.370 |

### 3.3 油门 / 刹车对抓地的影响

抓地公式里**没有任何油门或制动项**（没有载荷转移、没有摩擦圆）。油门只通过三条路径影响：

1. **驱动力沿车头**（`driving/continuous-motion.ts:152-156, 188-192`）：侧滑时车头指向弯内，`D·sinβ` 直接成为向心力，`D·cosβ` 抵消阻力。松油门 → 这一项归零（侧滑里连逃逸力也没有，`:159`）。
2. **包络**（3.2）。
3. `forward-up` 取消加速状态（`driving/vehicle-commands.ts:122-127`）。

**制动**（`input.reverse > 0`，`driving/continuous-motion.ts:204-237`）：沿"速度方向在路面上的投影"施加 `gripBrake = 2070 N`（当该方向与车头夹角 < arccos 0.8 = 36.9°）或 `slipBrake = 1415 N`（更大侧滑角），`:234-235`。`v_f < 0.5` 后 `reverseAccumulator` 累加，超过 0.2 s 才给倒车推力 `backwardAccel = 1825 N`（`:207-217`）；`v_f < 0.5` 且 `|v_r| < 0.2` 且还没到倒车时直接把速度清零（`:219-223`）。制动不改变轮胎侧向力，但会降低车速 → `exp(−v_f/25.468)` 变大 → 转向权限变大（"刹车入弯"靠的是这个）。

**阻力**（`driving/continuous-motion.ts:241-270`）：`−3·v − 0.663·|v|·v`（N，路面系数 1）。极速：2304 N → 56.73 m/s（204.2 km/h）；4916 N → 83.88 m/s；氮气（×1.85974）→ 78.16 m/s；小喷（×2.178）→ 84.77 m/s；瞬间加速 ×1.19 → 62.08 m/s。

**倒车时的恢复力**（`driving/continuous-motion.ts:193-199`）：`v_f < 0` 且按着油门时，沿车头额外施加 `massGravityForce × min(5, bodySpeed)`（非漂移）或 `massGravityForce × bodySpeed`（`activeDrift || oneSubstepDrift`）。侧滑角 > 90° 时这就是 `980 × v` N（60 m/s 时 588 m/s²），效果是把"沿车头反方向"的速度分量在几个子步内清零。

### 3.4 抓地过弯 vs 侧滑过弯（推导值，非实测）

抓地分支：`a_c = (49δ + 98s)·sqrt(1−s²)`，`s = |sinβ|`；速度损失率 `= (49δ + 98s)·s + 0.253·(49δ + 98s)`（再加阻力、减驱动）。因为 `ω = δ·v` 是运动学的，侧滑角由所需向心力反解：`s = (a_c − 49δ)/98`。

稳态过弯速度（给定半径，状态 0，油门按住）：

| 半径 R | 抓地（2304 N） | 抓地 + 氮气（4285 N） | 50.19° 逃逸侧滑（4916 N） | 50.19° 侧滑 + 氮气（9142 N） |
|---|---|---|---|---|
| 40 m | 117.8 km/h（β 15.0°，2.73 g） | 140.9 km/h（24.1°） | 156.8 km/h（+6.0 m/s² 仍在加速） | 203.5 km/h |
| 60 m | 136.0 km/h（13.3°，2.43 g） | 166.3 km/h | 192.0 km/h（−0.55） | 249.2 km/h |
| 100 m | 158.0 km/h（10.6°，1.96 g） | 199.4 km/h | 247.9 km/h（−13.6） | 321.7 km/h（−8.7） |
| 150 m | 172.5 km/h（8.3°） | 223.8 km/h | 303.6 km/h（−29.8） | 394.0 km/h（−35.8） |

- 逃逸侧滑（无加速）的**平衡点**是 50.19°、52.6 m/s（189 km/h）、R ≈ 58 m。半径更大时它掉速，半径更小时它加速。
- 同一半径下"每 g 的掉速"：216 km/h 时抓地约 6.0 m/s²·g⁻¹（例如 1.08 g / 5.7° 侧滑 → 净掉 6.5 m/s²），逃逸侧滑约 1.2 m/s²·g⁻¹（4.8 g → 5.6 m/s²）。
- 抓地分支里满舵没有稳态：60 m/s 时运动学 ω·v = 59.6 m/s²，而轮胎在 45° 侧滑时最多给 49.6 m/s²，所以满舵会把车甩成大侧滑并以 ~50 m/s² 掉速。高速抓地过弯必须用占空比控制转向。
- 尾段（滑移分支、β < 50.2°、D = 2304）在 30° 侧滑时稳态为 45.4 m/s（163 km/h）、R ≈ 103 m，略优于同半径抓地（158 km/h）；带氮气时 67.5 m/s（243 km/h）、R ≈ 152 m，优于抓地 + 氮气（223.8 km/h）——因为滑移分支没有 `cornerDrag`。

---

## 4. 碰撞处理

### 4.1 什么算碰撞

主碰撞箱（`driving/track-collision.ts:119-134`）：中心 = 车身位置 + `up × verticalOffset`（`rawHeight = 1 ≤ 1` → `verticalOffset = 1`），半尺寸 = `rawHalfWidth × scaleX`（0.721）、`rawHalfLength × scaleY`（0.969）、`0.7 × verticalOffset`（0.7）。即箱体覆盖车身位置上方 0.3–1.7 m，**低于 0.3 m 的矮墙碰不到**。

对 `track.queryObb(box)` 返回的每个接触（`:136-197`）：

- `incidentSpeed = dot(normal, v) ≥ 0` → 跳过（正在离开，不算碰撞，`:139`）。
- 否则 `responseHit = true`，**`steeringEnvelope = 0`**（`:142-143`）。
- `normal.y > 0.65` 或处于 MR/HW 接触 → **高位接触**（`:144-151`）：`v = 切向分量 − 0.7·|dot(forward, normal)|·入射法向分量`；只做俯仰/侧倾角速度响应（`:289-301`）；**不计 crash、不动任何气槽**。
- 否则 **低位接触（墙）**，`lowHit = true`：
  - `countOrdinaryResultCrash()`：每 2 s 最多计 1 次（`driving/collision-events.ts:47-55`）。
  - `applyCollisionDriftGaugePreserve(true)`：`pendingGauge × 0.7`；充能器激活时 **×100**；`pendingGauge > 0` 时置 `tachometerGaugePreserveMarker`（`driving/drift-gauge.ts:90-105`）。
  - `impact = |入射法向速度|`；`impact > 10` → `strongLateralCollision`；`collisionMotionHit = true`；强度取 max（`:156-160`）。

### 4.2 速度与偏航的响应公式（`driving/track-collision.ts:162-196`）

设入射法向速度大小 `n = impact`（m/s）、切向速度大小 `t = |lateralVelocity|`：

```
法向：v_n' = +0.5·n            （反弹为入射法向速度的一半；recoil = −1.5 × incoming）
切向：v_t' = t − min(1.5·n, 0.6·t)
recoil.y = 0
```

即：法向恢复系数 0.5，切向最多损失 60% 或 1.5 倍法向冲击（取小者）。

**低速贴墙转向补救**（`:172-194`）：`v² < 100`（< 10 m/s）且 `!activeDrift` 且接地且 `input.forward === 1` 且 `rawSteer = ±1` 时额外施加：`recoil += normal × (3·a + 1)`、`recoil += body.right × (3·a + 1) × steer`、`ω_y += (6·turnAmplifier + 2) × steer`，其中 `a = dot(normal, −forward)`（车尾对墙时为 +1）。这会在低速顶墙时给一个强烈的偏航和离墙推力。

**偏航冲量**（`driving/track-collision.ts:304-316`，用**回弹后**的速度）：`halfImpact = |dot(normal, v)·0.5| = 0.25·n`，`impulseScale = clamp(0.25·n, 1, 50)`；`f = dot(normal, forward)`、`r = dot(normal, right)`；`|0.8f| ≤ |r|` 时 `yaw = f·(r ≤ 0 ? 1 : −1)·scale`，否则 `yaw = r·(f ≤ 0 ? −1 : 1)·scale`；只有 `yaw × ω_y ≤ 1` 时才加到 `ω_y` 上。正面撞墙（r = 0）没有偏航冲量；45° 撞墙、n = 10 m/s 时约 1.8 rad/s。

### 4.3 `timeAttackTachometerCollision().crash` 是什么

`driving/tachometer.ts:137-148`：

```
crash = !isNaN(speed) && !isNaN(minimumSpeed) && speed >= minimumSpeed
      = cachedDisplaySpeedKmh >= wallCollGaugeMinVelBound (200 km/h)
```

它**不是"发生了碰撞"**，只是一个"此刻显示速度 ≥ 200 km/h"的门槛，在 `beginWallGaugeWindow` 里当门用（`driving/collision-gauges.ts:186`）。`charging` = 主气槽观察窗口开着；`timerEnabled` = 有待付的退气；`cooldownMs` = 3000。

### 4.4 墙撞 tick 怎么来

`collisionMotionHit` 每帧开头清零（`driving/frame-update.ts:70`），在低位接触且有入射速度的子步置 true（`driving/track-collision.ts:158`；障碍 `driving/track-collision.ts:248`；车车碰撞 `driving/vehicle-commands.ts:365`）。环境在每个 4 ms update 后读它（`env/env.mjs:574`），一个决策内只要有一次就 `wallHit = true`（`env/env.mjs:673`）。**贴着墙滑但没有朝向墙的速度分量时 `incidentSpeed ≥ 0` 被跳过，不产生 tick、也不累加复位计时。**

### 4.5 碰撞的每一个气槽效果

| 效果 | 条件 | 数值 | 出处 |
|---|---|---|---|
| `pendingGauge × 0.7` | 任何低位墙接触（每个子步、每个接触面各乘一次） | 0.7；充能器激活时 **100** | `driving/drift-gauge.ts:94-104`；`driving/track-collision.ts:155` |
| 主气槽观察窗口 | `crash`（速度 ≥ 200 km/h）、容量 ≠ 1、`wallCollisionAnchorMs === 0`、`now > resetRefillAnchorMs + 3000` | 锚点 = 当前帧 `nowMs` | `driving/collision-gauges.ts:182-192`；`driving/collision-events.ts:93-97` |
| 主气槽退气 | 锚点后 500 ms 的第一帧：`loss = wallCollisionPreSpeedKmh − 当前显示速度` | `loss ≥ 200` → 1.01；`loss < 50` → 0；否则 `(loss − 50)/150` | `driving/collision-gauges.ts:195-216` |
| 退气到账 | 结算时刻起 500 ms 内每子步 `2 × fraction × 3860 × seconds`，上限 3860 | 合计 `fraction × 3860` | `driving/collision-gauges.ts:152-179` |
| 瞬间加速气槽 | 撞击时速度 ≥ `instAccelGaugeMinVelBound`（本车 0 km/h，即总是）、锚点为空、距上次冷却 > 3000 ms；500 ms 后 `loss ≥ 50 km/h` | `+0.15 × 2000 = 300`；充能器激活 `+0.24 × 2000 = 480` | `driving/collision-gauges.ts:113-149` |
| `steeringEnvelope = 0` | 任何有入射速度的接触 | — | `driving/track-collision.ts:143` |
| `resultCrashCount` | 每 2 s 最多 +1 | 仅统计 | `driving/collision-events.ts:47-55` |
| 自动复位计时 | 见 5 | — | `driving/automatic-reset.ts:27-58` |

`wallCollisionPreSpeedKmh` / `instantWallPreSpeedKmh` 是**碰撞发生那一帧之前一帧末尾**的显示速度（锚点为 0 时每帧刷新，`driving/collision-gauges.ts:120-123, 199-202`）。所以"损失"是 500 ms 窗口内**总速度**（不是沿赛道速度）的差。

碰撞**不**取消 `activeDrift`、不动 `committedGauge`、不动氮气槽、不改 `physicsState`。

---

## 5. 复位 / 卡住处理

### 5.1 引擎侧只产生"请求"

| 请求 | 条件 | 出处 |
|---|---|---|
| `automaticResetRequest`（低位墙） | 连续 `responseHit && lowHit` 超过 **1 s**（任何一子步不满足就清零） | `driving/automatic-reset.ts:32-37, 60-71` |
| `automaticResetRequest`（高位接触） | 连续 `responseHit && !lowHit` 超过 **1 s** | `driving/automatic-reset.ts:38-43` |
| `automaticResetRequest`（障碍） | 连续障碍碰撞超过 **0.4 s** | `driving/automatic-reset.ts:46-58` |
| `automaticResetRequest`（定向挤压） | 障碍 `pressMode === "directional"` | `driving/automatic-reset.ts:74-84`；`driving/track-collision.ts:272-283` |
| `railResetRequest` | "리셋" 路面、轨道几何异常 > 0.5 s、离轨后无法关联路线 | `driving/contact-preparation.ts:104-106`；`driving/rail-frame.ts:73-77`；`driving/rail-transitions.ts:105-108` |
| `lowSpeedAutomaticResetActive` | 按着油门或倒车、`automaticResetInteractionActive`、`!fullPhysicsBypass`、`v² ≤ 1` | `driving/vehicle-commands.ts:452-462` |
| `hard-stop` 挤压 | 障碍 `pressMode === "hard-stop"`：线速度、角速度清零，`pressProtected1C0 = true` | `driving/automatic-reset.ts:87-101`；`driving/track-collision.ts:268-271` |

### 5.2 浏览器里这些请求会做什么

`timeattack/driving-loop.ts:99-100` 每帧先跑 `checkLowHeightReset` 和 `checkAutomaticReset`：

- `body.position.y < −5` → `prepareLowHeightResetPose`（y 置 0、速度清零）+ 复位（`timeattack/automatic-reset.ts:50-62`）。
- `consumeAutomaticResetRequest()` 为真 → `initiateSpeedReset(false)`（`:81-83`）。
- 低速条件连续 **> 2 s** → 复位（`:85-95`）。
- `consumeRailResetRequest()` → 复位（`timeattack/driving-loop.ts:124, 144-146`）。
- 玩家按复位键 → `handleSpeedReset(true)`（`timeattack/driving-input-bridge.ts:196-200`）；物理层的 `reset` 命令本身是空操作（`driving/vehicle-commands.ts:131-133`）。

`beginVehicleReset(immediate)`（`driving/reset-runtime.ts:104-126`）：`fullPhysicsBypass = true`；`wallCollisionAnchorMs = 0`；**非立即复位时先 commit 漂移气**，然后 `resetRefillAnchorMs = now`，若 `committedGauge ≠ 3860` 则 `resetRefillInitial = resetRefillRemaining = 1.01` → 500 ms 内把气槽补到满（与墙撞退气同一套机制）。复位期间 `advanceVehicleFrame` 只清速度、推进状态计时和退气（`driving/frame-update.ts:77-93`）。随后 `advanceCheckpointReset` 把车放到当前 section 的检查点并清零速度（`timeattack/checkpoint-reset.ts:50-60` → `driving/reset-runtime.ts:136-151`）。**复位过渡的时长定义在生成代码的复位状态机里，本次未追踪。**

### 5.3 无头环境里

`env/env.mjs` 从不调用 `consumeAutomaticResetRequest` / `consumeRailResetRequest` / `lowSpeedAutomaticResetActive`，也没有复位键；`fullPhysicsBypass` 永远是 false。所以**在环境里这些复位一个都不会发生**：连续顶墙 > 1 s、卡住 > 2 s 都不会复位，episode 只会被环境自己的判据终止（出界、腾空 > 3 s、8 s 无进度、240 s 超时，`env/env.mjs:609-634`）。

---

## 6. 可用按键利用的机制、quirk、以及环境与真实游戏循环的差异

### 6.1 纯按键可利用的机制（按潜在收益排序）

1. **漂移键只是"起漂按钮"，按住反而有害**。`oneSubstepDrift`（逃逸力 4916 N、小喷窗口的来源）要求 `!activeDrift && !triggerPhase`（`driving/steering-tires.ts:145`）。按住漂移键 = 驱动只有 2304 N、永远不开小喷窗；松开后只要侧滑角 > 50.2° 立刻换成 4916 N。**最优用法是：按一下漂移（带方向）→ 0.2 s 触发 → 侧滑角过 50.2° 后松开漂移键 → 用方向键把侧滑角稳在 50–57° → 侧滑结束瞬间 commit + 开小喷窗 → 松油门再踩。** 触发阶段 0.2 s 结束后 `driftDecay` 还要 0.4 s 才归零，新漂移最早在起漂后 0.6 s 才能被接受；最短循环 0.6 s，其中集气窗口 0.4 s（前 0.2 s ×3）。
2. **侧滑里开氮气/小喷/瞬间加速**（`driving/continuous-motion.ts:187-191`，先替换成 4916 N 再乘 `boosterFactor`）：氮气 9142.5 N、小喷 10708.4 N、瞬间加速 5850 N（< 200 km/h 时 ×2.38）。50.19° 时向心 79.9 / 91.9 / 54.6 m/s²。这是引擎里最强的过弯手段；`docs/record-chase-playbook.md:121` 记录策略目前不在侧滑时点氮气。`KART_MASK_NITRO=1` 会在 `physicsState` 非 0/18 时禁掉氮气按键（`env/env.mjs:715-716`），侧滑本身是状态 0，不受该 mask 影响。
3. **双重增压（状态 10）**：氮气开始后 **622–983 ms**（`trunc(3112/100×20)` 到 `trunc(3112/100×30)+50`）内再按一次氮气、且显示速度 ≥ 100 km/h → 933 ms 时切到状态 10，剩余 2179 ms 驱动力再 ×1.07（`driving/booster-state.ts:157-210`；`driving/continuous-motion.ts:177-179`）。默认 `dualBoostAuto = true` 不会自动触发（`classify` 返回 7 → `< 6` 被清，`driving/booster-state.ts:207-209, 189-192`），必须手动按第二次。`KART_MASK_NITRO=1` 会禁掉这次按键。
4. **充能器**（本车 `chargerEnabled = true`）：每用满 5 个氮气激活 3750 ms（`driving/booster-state.ts:93-105`）。期间漂移充能 ×2（`driving/drift-gauge.ts:55-56`）、速度充能 350→700 /s（`driving/motion-state.ts:70-73`）、墙撞瞬间气槽 300→480（`driving/collision-gauges.ts:131-134`）、**墙撞 `pendingGauge × 100`**（`driving/drift-gauge.ts:102-104`，每个接触子步各乘一次）。只要漂移窗口开着且 `pendingGauge ≥ 39`，充能器期间擦一下墙就是满格 3860（commit 时封顶）。观测里有 `charger_pending/5` 和 `charger_active`（`env/observation.mjs:212-213`）。
5. **转向包络的点反打重置**（3.2 第 2 条）：不取消加速就能恢复满转向角。
6. **速度充能**：显示速度 ≥ 120 km/h、`physicsState === 0`、不在漂移窗口里时，主气槽每秒 +350（`driving/contact-preparation.ts:83-95`；`driving/motion-state.ts:62-79`）——11 s 跑满一格。任何加速状态（1/2/3/4/10）期间不充。瞬间加速气槽同样只在状态 0 充 140 /s（加速中 40 /s）（`driving/collision-gauges.ts:102-109`）。
7. **瞬间加速在 < 200 km/h 时翻倍**（`driving/continuous-motion.ts:180-186`），气槽按 1000 /s 消耗直到空（`driving/collision-gauges.ts:96-100`），≥ 400 即可用（`driving/vehicle-commands.ts:108-111`）。
8. **起步喷**：`startAtMs ± 100 ms` 内的 `forward-down` 或 `forward-up` 触发状态 1，1.4 s，驱动力 3955.56 N × 1.534（动画槽 2/4/5/6 时 ×1.85974）（`driving/vehicle-commands.ts:394-403`；`driving/continuous-motion.ts:163-172`）。环境里 `raceStartMs = 0`，所以第 0 个决策按油门就拿到（`env/env.mjs:476-478`；`env/action.mjs:101-107`）。
9. **墙撞退气**：≥ 200 km/h 撞击、500 ms 内掉 ≥ 50 km/h → `(loss − 50)/150` 格（上限 1.01 格 = 满氮气）+ 300 瞬间气槽；3 s 冷却。损失 200 km/h 才满格，代价是几乎停车——单看时间不划算，但 60–120 km/h 的损失给 0.07–0.47 格。
10. **侧滑 latch 永久化**：第一次起漂后 `driftTailLatch` 几乎不清除，之后任何 > 50.2° 的侧滑（撞墙甩尾、故意甩尾）结束都会开小喷窗。

### 6.2 Quirk 清单

| # | Quirk | 出处 |
|---|---|---|
| Q1 | 触发阶段不随漂移键松开而取消：16 ms 的漂移键点按也会跑完 0.2 s 触发、打开集气窗、进入 0.4 s 尾段 | `driving/vehicle-commands.ts:502-503`；`driving/steering-tires.ts:149-176` |
| Q2 | 任何方向键松开都会结束漂移；左右换向也会；按住漂移键时再按方向键不会重新起漂 | `input/driving-input.ts:205-215` |
| Q3 | `drift-start` 在 `driftDecay > 0`（起漂后 0.6 s 内）被静默丢弃，但 `state.driftDirection` 仍被改写 | `driving/vehicle-commands.ts:86-92` |
| Q4 | 按住漂移键时侧滑分支用原始 `steer × 0.1745329`，绕过速度衰减和包络；尾段用 `steeringAngle` | `driving/steering-tires.ts:222` vs `:230` |
| Q5 | 小喷窗口只在 `oneSubstepDrift` 侧滑**结束**的子步打开，不是在松键时；按住漂移键的漂移永远不开窗 | `driving/steering-tires.ts:319-323` + `:145-147` |
| Q6 | `B50` 在 `v_f ≤ 0` 时也会打开（只是 latch 被清） | `driving/steering-tires.ts:321-322` |
| Q7 | 在侧滑未结束时重新起漂，触发到时不会重置 `driftGaugeElapsed / pendingGauge`（×3 权重不重获） | `driving/steering-tires.ts:162-166` |
| Q8 | `driftGaugeElapsed` 被漂移充能和速度充能共用 | `driving/drift-gauge.ts:47`；`driving/motion-state.ts:69` |
| Q9 | `forward-up` 取消状态 0..12，包括小喷本身、双重增压、起步喷 | `driving/vehicle-commands.ts:122-127` |
| Q10 | 小喷触发会覆盖正在跑的氮气（`physicsState = 2`，剩余氮气时间作废）；状态 2 期间不能点氮气 | `driving/vehicle-commands.ts:137-146`；`driving/booster-state.ts:67` |
| Q11 | 充能器激活时墙撞把 `pendingGauge × 100`（每子步） | `driving/drift-gauge.ts:102-104` |
| Q12 | `v_f < 0` 且按油门时的恢复力在侧滑里是 `980 × bodySpeed` N（60 m/s → 588 m/s²） | `driving/continuous-motion.ts:193-199` |
| Q13 | 墙撞法向恢复系数 0.5、切向最多丢 60%；低速（< 10 m/s）顶墙 + 油门 + 方向有额外大偏航 | `driving/track-collision.ts:162-194` |
| Q14 | 墙撞偏航冲量用回弹后的速度（`0.25 × n`），且 `yaw × ω_y > 1` 时不加 | `driving/track-collision.ts:308-315` |
| Q15 | 碰撞箱底面在车身位置上方 0.3 m，矮墙碰不到 | `driving/track-collision.ts:119-134` |
| Q16 | `updateModeInventory` 只在 `committedGauge === 3860` 时转换，溢出丢失；槽满时新氮气也丢失 | `driving/vehicle-commands.ts:433-445` |
| Q17 | 腾空时清 `activeDrift / oneSubstepDrift / triggerPhase`，但保留 `driftDecay`、集气窗口和 latch | `driving/frame-pipeline.ts:152-158` |
| Q18 | `groundSpeed ≤ 5` 会清掉全部漂移状态并立刻 commit | `driving/steering-tires.ts:286-292` |
| Q19 | `wheel-recovery`：1–3 个轮子命中时补射缺失角，四角都找到则 `v_y += 0.18` | `driving/wheel-recovery.ts:47-90` |
| Q20 | 特殊路面扫描每子步把重力重置为 (0, −58.8, 0) 并清 `mrContact / hwContact` | `driving/special-road.ts:115-124` |
| Q21 | 状态 2 的 `stateRemainingMs = 0`，只能由 B44 或 `forward-up` 结束 | `driving/vehicle-commands.ts:144`；`driving/motion-state.ts:49-53` |

### 6.3 无头环境与真实游戏循环的差异

| # | 差异 | 影响 | 出处 |
|---|---|---|---|
| E1 | 环境每 4 ms 调一次 `update`（恒 2 个 2 ms 子步）；浏览器每个整数毫秒变化跑一次 stage，60 Hz 下每帧 16/17 ms → 8 个 2 ms 片 + 可能 1 个 1 ms 片 | 子步序列与 f32 舍入不同；`triggerTimer` 等按片长递减，语义相同 | `env/env.mjs:23,502-515`；`app/frame-loop.ts:101-111,129-160`；`vehicle/frame-clock.ts:33-43` |
| E2 | 帧级函数（显示速度缓存、充能器到期、双重增压、墙撞结算、模式缩放）在环境里每 4 ms 跑，浏览器每帧跑一次 | 结算/切换最多晚一帧（16 ms）；双重增压切状态 10、墙撞 500 ms 结算的时机有 ≤16 ms 偏差 | `driving/frame-update.ts:110-116` |
| E3 | 动画槽（影响 1.534 vs 1.85974）在环境里每 4 ms 更新，浏览器每个呈现帧更新 | 700 ms 切换点量化到帧 | `env/env.mjs:573`；`timeattack/stage-update.ts:130-135`；`env/kart-animation.mjs:29-32,56-69` |
| E4 | 环境不消费 `automaticResetRequest` / `railResetRequest`，不做低速 2 s、低位 y < −5 复位 | 浏览器里连续顶墙 > 1 s 或卡住 > 2 s 会复位到检查点并退满气；环境里策略可以无限蹭墙 | `timeattack/automatic-reset.ts:50-96`；`driving/reset-runtime.ts:104-126`；`env/env.mjs`（无对应调用） |
| E5 | 环境不调 `updateObstacles / registerObstaclePair / commitObstacleSnapshot / updateEvents / registerEventPairs / commitEventSnapshot / updateMovingRoads` | 若赛道有移动障碍、事件或移动路面，无头环境里它们是冻结/缺失的（**未验证 village_R01 是否有**） | `vehicle/normal-race-coordinator.ts:74-83`；`timeattack/stage-update.ts:93` |
| E6 | 复位后 `update(4)`、`update(8)`、`synchronizeClock(0)` → 第一步的 `update(nowMs = 4)` 因 `lastMs === 0` 得到 `elapsed = 0`，没有物理 | 第一个决策少 4 ms 物理 | `env/env.mjs:446-450`；`vehicle/frame-clock.ts:33-34` |
| E7 | 环境没有 `nitroSeamless`（浏览器默认模式 "off"，行为相同；"manual" 模式下失败的氮气按键会缓存 200 ms） | 默认无差异 | `input/nitro-seamless.ts:10-52`；`timeattack/stage-update.ts:95` |
| E8 | 环境从不调 `setDualBoostAuto`，用类默认值 `dualBoostAuto = dualBoostAutoArm = true` | 两种设置下双重增压都需要手动第二次按键（已推演） | `generated/driving.js:64-65`；`driving/vehicle-commands.ts:27-30` |
| E9 | 环境按"先全部松开、再全部按下"的固定顺序派发按键；浏览器按真实事件顺序 | 16 ms 决策粒度下等价；"左右都按"= 右（后按的），`both → right` 会触发 `drift-stop` | `env/action.mjs:70-81`；`input/driving-input.ts:147-166,205-215` |
| E10 | 环境用 `off-track / airborne / stalled / timeout` 终止 episode；浏览器没有这些终止 | 训练分布里的"出界"在真实游戏里只是继续跑 | `env/env.mjs:609-634` |
| E11 | 观测里没有 `activeDrift` 与 `oneSubstepDrift` 的区分（只有 `state.drifting`）、没有 `triggerPhase` / `driftDecay` / `steeringEnvelope` / `driftGaugeWindow`（`KART_OBS_EXTRA=1` 才加窗口和溢出）、没有双重增压就绪态 | 策略只能从侧滑角和历史动作推断自己处于哪种分支、尾段还剩多久、转向是否被包络锁住 | `env/observation.mjs:198-214,304-314`；`driving/frame-pipeline.ts:199-201` |

### 6.4 `item-effects.ts` 确认

`VehicleItemEffects` 只在 `installVehicleItemMode` 里创建（`driving/item-mode.ts:80-94`），而后者只在 `speedRaceMode.kind === "item"` 时被调用（`driving/construct-vehicle.ts:71-72,102`）。计时赛里 `vehicle.itemEffects` 是 `undefined`，`itemMode` 是 false，所以 `driving/frame-pipeline.ts:108-109,137,147,152`、`driving/frame-update.ts:93,99`、`driving/reset-runtime.ts:79,107`、`driving/automatic-reset.ts:83` 里的 `itemEffects?.` 全部是空操作；`startVehicleItemBooster` 在 `!itemMode` 时直接返回 false（`driving/item-mode.ts:135`）；`use-item-or-booster` 在道具赛提前返回、计时赛走氮气（`driving/vehicle-commands.ts:99-103`）。**结论：计时赛无道具时 item-effects 不可能生效。**

---

## 7. 开放问题 / 不确定

1. **village_R01 是否有 `obstacleAnimators` / `movingRoadTriangles` / `eventRuntimes`**：需要加载赛道才能确认（本次未运行）。若有，E5 是实质差异。
2. **"只有普通路面"未重新验证**。代码层面的含义是：路面标签不是 `dirt` / `slip` / `rail` / `MR` / `HW` / `bcharge` / `점프` / `리셋` / `BH` / `MZ` / `BS` / `JM` / `DJ` / `DF*` 时，`driving/steering-tires.ts:118-119,134-144,180-217,252-265`、`driving/road-consumers.ts:64-167`、`driving/contact-preparation.ts:75-106`、`driving/continuous-motion.ts:256-260`、`driving/rail-capture.ts:82-87` 的分支全部不生效。
3. **复位过渡时长**（`advanceState` 在生成代码里）未追踪；只知道它会把车放到当前 section 的检查点并清零速度。
4. **1:32.320 基准的录制帧率**未核实；E1–E3 说明浏览器帧率会改变子步切分和帧级函数的时机，但不改语义。
5. **第 3.4 / 2.5 节的数值全部是公式推导**，没有在游戏里实测；与 `docs/record-chase-playbook.md` 的实测（grip 20–30 m/s²、R≈50 m 弯 234–249 km/h）量级一致，但精确值可能有偏差。
6. **车身坐标与赛道 left/right 的对应**没有追到路网层；本文只保证"左键 → `rawSteer = +1` → 力沿 `body.right`、ω_y > 0"这一链条。
7. **碰撞箱**用的是 `collisionShape.scaleX/scaleY/rawHeight`，它们是 `runtime.eventScalePrimary` 的 getter（`driving/construct-vehicle.ts:88-99`）；计时赛里没有 scale 事件时恒为 1。
