# KartSimRL2 · 跑跑卡丁车 KartSim 强化学习管线

基于原生 [KartSim](https://github.com/kbl13350/KartSim)（放在本仓库同级目录 `../KartSim`，不做任何修改）的无头强化学习训练管线。纯 PPO 从随机初始化开始学习，不使用任何真人录像或行为克隆。

> **公开版本说明**：本仓库是训练管线与实验记录的公开快照。`runs/`、`exports/`、`logs/`、`data/telemetry/` 未包含。运行前先把原生 KartSim 克隆到同级目录（`git clone https://github.com/kbl13350/KartSim.git ../KartSim`），执行 `./link-native.sh`，再按下面的步骤安装依赖。本仓库暂未附加开源许可证。

> **2026-12-10 接力改动**（详见 `docs/record-chase-playbook.md` “接力” 一节）
>
> 1. **reward 去量化**（`env/env.mjs`）：原生 route distance 只在过 gate（约 9.6 m 一个）时前进，
>    每 8 拍有 1 拍多拿 2 m；并且在每圈 3 处“路线压缩缺口”完全停滞 1.0–1.4 s。现在 reward =
>    （route distance + 缺口里车自己走的路）× 0.9163 的 200 ms 因果滑动平均（终止时把窗口余量
>    一次结清，总量精确），仍是“只奖励结果”：进度 − 10/秒。`KART_REWARD_ROUTE=1` 恢复旧口径。
> 2. **粘性扰动探索**（`python/kartrl/explore.py`）：前 N 个环境以 ε 概率把 1–2 个动作头
>    换成随机合法动作并保持若干拍；扰动样本以较小权重（`--explore-weight`，默认 0.3）参与
>    策略更新，`log pi_old` 记的是实际执行动作在策略下的概率。
> 3. **8 变体评测**（`train.py` / `tools/eval-multi.py`）：8 局完整比赛，只在起步做极小扰动
>    （slot 0/1 + GO 后 48 ms 的两次强制转向），`best.pt` 按 8 局**均值**提升；单条确定性轨迹
>    的波动可达 ±2 s，不能用来判断改动好坏。
> 4. **出生课程**：`KART_SPAWN_SPEED_PROFILE`（由自家 telemetry 生成的速度剖面）、
>    `KART_SPAWN_POOR_FRAC`（一部分中途出生完全不带氮气/集气/EX）。
> 5. **统一 action mask**（采样/更新/评测/探索共用）：nitro / instant / boost 三个 rail 全部
>    默认关闭——实测它们会改掉策略依赖的 previous-action 位，旧策略直接崩（6–33 s/局）。
> 6. worker 帧增加 finishMs（4 ms 精度）、boostUses、instantUses、gaugeWasted 与 5 字节 mask；
>    `.ksv` 导出修复了 startSlot 口径（`spawn.startSlot` / 顶层 `startSlot`）。

> **2026-12-11 接力改动（二）**（详见 `docs/record-chase-playbook.md` “接力二” 一节）
>
> 1. **规则叠加诊断**：`tools/policy-js.mjs`（checkpoint 的 actor 导成 float32 JS 前向，
>    实测复现 97,256 ms）+ `tools/overlay-eval.mjs`（在策略动作上叠一条规则量反事实）。
>    只用于诊断，不进训练、不算成绩。
> 2. **集气账拆分**（`env/env.mjs`）：每拍 info 增加 `gaugeGenerated` / `gaugeWastedCommit` /
>    `gaugeWastedInventory`。
> 3. **贫气态滑移探索**：`--explore-mode slide`（漂移键 + 左/右）配合
>    `--explore-where poor`（无氮气、无加速、气槽 < 0.6 时才注入）。
> 4. **按头熵系数**：`--entropy-head-scale`（方向,油门,漂移,氮气,instant 的倍数）。
> 5. `scripts/relay-run3.sh`（batch ×2、lr 4e-6→2e-6、贫气路段出生）、`relay-run3c.sh`
>    （一半从起点出发、slot 0/1 随机、窄出生带）、`relay-run3d.sh`（同 3c 但用原 reward
>    `KART_REWARD_ROUTE=1`）、`relay-run3f.sh`（record run 原配方）。结论见 playbook “接力二”。



- 赛道：`village_R01`（城镇高速公路，双圈，单圈 3454.97 m）
- 车辆：`疾影迅 #1587`（国服标准速度、无改无宠裸车；参数取自 DataPack2 `param@cn.xml` 原生解析）
- 决策拍子：32 ms（31.25 Hz），每拍推进 8 次原生 4 ms `update`（每次内部再拆 2 ms 物理子步）
- 动作：5 个离散头（方向 4、油门/刹车 3、漂移 2、普通氮气 2、三段/迅加速 2）
- 观测：88 维浮点
- 物理：原生 `AL` 车辆状态机 + `_L` TrackWorld，无渲染、无音效

## 目录

| 路径 | 内容 |
|---|---|
| `env/` | 无头环境。`world.mjs` 加载原生赛道/车辆，`provider.mjs` 赛道几何，`action.mjs` 按键语义，`observation.mjs` 观测，`env.mjs` 环境，`worker.mjs` 物理进程（Unix Socket；Windows 走 loopback TCP） |
| `python/kartrl/` | `pool.py` 多进程池、`model.py` Actor/Critic 与观测归一化、`ppo.py` 多离散 PPO、`train.py` 训练/评估/断点、`dashboard.py` 手机看板、`benchmark.py` 门槛 3 |
| `tools/` | `gate1.mjs`、`gate2.mjs`、`export-ksv.mjs`、`autopilot.mjs`（仅用于门槛验证的规则驾驶员，不参与训练） |
| `scripts/` | `run_overnight.sh`、`launch_overnight.sh`、`stop_training.sh`、`status.sh`、`smoke.sh`；Windows 对应 `run_overnight.ps1`、`launch_overnight.bat`、`stop_training.ps1` |
| `data/` | 车辆配置缓存、门槛 1 的动作序列 |
| `exports/` | `best_*.ksv`、配套 `.actions.json`、`.validation.json` |
| `runs/` | 训练目录（metrics、checkpoints、status.json、门槛报告） |
| `logs/` | 训练/看板/worker 日志 |

## 快速开始

```bash
# 1. 链接原生资源（只需一次；默认 ../KartSim）
./link-native.sh

# 2. 环境（已创建 .venv，含 torch 2.15.0 / numpy）
source .venv/bin/activate        # 或直接用 .venv/bin/python

# 3. 冒烟（约 5 分钟，含断点恢复、阶段 2 初始化、.ksv 导出/回放校验）
bash scripts/smoke.sh

# 4. 正式挂机（后台、双阶段、自动切换、手机看板）
bash scripts/launch_overnight.sh

# 5. 查看状态 / 停止
bash scripts/status.sh
bash scripts/stop_training.sh
```

Windows（PowerShell 5.1/7，先把 `.venv` 建好）：

```bat
REM 两阶段挂机（新窗口）；退出码写日志，看板同样在 8791
scripts\launch_overnight.bat
REM 停止训练 + 看板 + worker
powershell -ExecutionPolicy Bypass -File scripts\stop_training.ps1
```

Windows 没有 `AF_UNIX`，`pool.py` 会自动令 `KART_WORKER_TRANSPORT=tcp`，worker 连 `127.0.0.1` 的临时端口；POSIX 上默认仍是 Unix Socket，可用同名环境变量强制 `tcp` 或 `unix`。

看板：`http://<本机局域网IP>:8791`（当前机器 `http://172.20.10.3:8791`）

> 端口说明：配置区的 8790 已被本机原生 KartSim 集群服务（`kart-data`）占用并返回 `CLUSTER_KEY_INVALID`，为避免影响游戏后端，看板改用 8791；可用 `DASHBOARD_PORT=xxxx` 覆盖。，手机竖屏深色主题，每 30 秒自动刷新。

## 三道门槛

### 门槛 1：`.ksv` 导出与回放（通过）

```bash
# 用规则驾驶员产生一条 2 圈完整动作序列（仅验证用）
node --import ./env/register-raw.mjs --import tsx tools/autopilot.mjs \
  --episodes 1 --out data/gate1/autopilot-actions.json
# 两次重放逐帧对比 + 导出 .ksv + 原生 decodeKsvFile 校验
node --import ./env/register-raw.mjs --import tsx tools/gate1.mjs \
  data/gate1/autopilot-actions.json data/gate1/autopilot.ksv
```

结果（`runs/gate1` 对应报告 `data/gate1/autopilot.gate1.json`）：

| 项目 | 结果 |
|---|---|
| 同一 32 ms 动作序列两次重放 | 6570/6570 拍逐位一致，`.ksv` 字节完全一致 |
| 原生 `decodeKsvFile` 解码 | 成功，2175 帧，v12 + zlib(pako) + XOR 封装 |
| 文件头圈速 / 回放过线 | 210240 ms / 210300 ms，偏差 +60 ms（100 ms 采样正常范围） |
| 量化位置误差 | 最大 0.85 m（KSV 量化步长 0.1 m 量级） |
| 原始动作序列 | 与 `.ksv` 同目录保存 |

### 门槛 2：全按键物理生效（8/8 通过）

```bash
node --import ./env/register-raw.mjs --import tsx tools/gate2.mjs
```

| 项目 | 实测 |
|---|---|
| 左右同按 | 原生累加器同时保持左右键；`both` 释放一侧立即快拉（rawSteer +1/-1 翻转） |
| 刹车 | 1 秒内 121.9 → 62.2 km/h（松油门对照 121.9 → 60 以下无此减速） |
| 松油门再重踩小喷 | 漂移结束进入 0.48 s 窗口后 forward-up/down → 原生 physicsState=2，53 → 68.6 km/h |
| 连续两次漂移小喷（连喷） | 两个漂移周期各重开 0.48/0.49 s 窗口，均触发 state=2，53.0 → 68.6 / 48.6 → 65.9 km/h |
| 普通氮气 | 消耗 1 格，physicsState=3，116.8 → 134.9 km/h |
| 三段/迅加速 | 立即生效，116.8 → 171.0 km/h（对照 134.4） |
| 氮气后约 1 秒叠三段 | 双喷状态 10 中叠 EX，192.3 → 223.5 km/h（纯氮气 211.6） |
| 起步喷 | 发车窗口内按油门触发原生起步加速 |

### 门槛 3：本机最优并发（3 进程 × 5 环境，CPU，torch 线程 1）

```bash
.venv/bin/python -m kartrl.benchmark --updates 5 --rollout 128
```

机器：MacBook Air M1（8 核，8 GB），macOS 14.5，Node 22.22，Python 3.13.1，torch 2.15.0。

| 进程×环境 | torch 线程 | 设备 | 整链 fps | 模拟倍速 | Update 占比 | 峰值内存（实测量） |
|---|---|---|---|---|---|---|
| 1×4 | 2 | cpu | 1738 | 55.6× | 16% | 1.23 GB |
| 2×3 | 2 | cpu | 2380 | 76.2× | 21% | 1.46 GB |
| 2×4 | 2 | cpu | 3521 | 112.7× | 26% | 1.49 GB |
| 2×5 | 2 | cpu | 3347 | 107.1× | 27% | 1.21 GB |
| 3×3 | 1 | cpu | 2532 | 81.0× | 30% | 0.72 GB |
| 3×4 | 1 | cpu | 3493 | 111.8× | 29% | 0.75 GB |
| 3×5 | 1 | cpu | 3924 | 125.6× | 31% | 0.74 GB |
| 4×2 | 1 | cpu | 3372 | 107.9× | 25% | 0.86 GB |
| **4×3** | **1** | **cpu** | **3993** | **127.8×** | **28%** | **0.91 GB（< 5.6 GB 门槛）** |
| MPS | — | — | — | — | — | 该 torch 版本 Metal `Linear` 崩溃（`MPSNDArray arrayViewWithShape`），固定排除 |

正式参数：`--workers 4 --envs-per-worker 3 --threads 1 --device cpu`（12 个并行环境）。重复测试的噪声约 ±10%，3×5 与 4×3 实际相当。

### 16 ms 决策（分支 `16ms`）

默认仍是 **32 ms**；设置 `KART_DECISION_MS=16`（Node/环境）或 `--decision-ms 16`（train/benchmark）切换。16 ms 是 62.5 Hz 决策、每次 4 个 4 ms 物理更新，物理公式不变。完整改动、门槛数据、浏览器逐拍一致性和训练配方见 `docs/16ms-decision.md`。

16 ms 门槛摘要：门槛 1 13134/13134 拍逐位一致（2174 帧，+56 ms，0.43 m）；门槛 2 8/8；门槛 3 最优 3×5，5872.6 决策/秒 = 94.0×，峰值 1.96 GB；`smoke.sh` 全流程通过；浏览器闭环 6415 拍 / 102624 ms / 0 碰撞 / 24 氮气，headless 重放 6416 个采样点 `firstDiff=null`，完赛标签差 8 ms。

## 训练

两阶段，`scripts/run_overnight.sh` 自动串联并支持断点续训（Adam 状态、观测归一化、阶段已用时长全部保存）：

1. **阶段 1（默认 1.5 h）**：奖励 = 前进米数 + 满一管气 +100 − 碰墙每拍 −0.4 − 失败 −50；`LR 3e-4 → 1e-4`，`entropy 0.01 → 0.005`。
2. **阶段 2（默认 8 h）**：加载阶段 1 的 `best.pt`（无 best 则 `ckpt.pt`），**收气奖励清零**；`LR 1e-4 → 3e-5`，`entropy 0.005 → 0.003` 线性衰减。

`gamma` 与 `rollout` 按决策间隔保持同一时间视野：32 ms 用 `gamma 0.995`、`rollout 256`；16 ms 用 `gamma 0.9975`、`rollout 512`（两者都是 8.192 s 回报视野）。

启动分布：25% 起点发车（发车窗口 1.2 s），75% 赛道中途随机点带速（79–230 km/h）带氮气（0–2 格）+ 随机集气与 EX 起步。掉出赛道、空中超 3 s、8 s 无有效前进、240 s 超时判负重置。

> 25/75 分布修复于 2026-12-06；此前训练（包括当前 1:51.07 权重）实际是 100% 中途起步，要获得该分布的泛化收益需要重新训练。2026-12-06 14:16 已按新分布启动第二次 9.5 h 训练（run `runs/overnight-20261206-141630`），同时把起步喷激活并入 boost 槽、侧滑角改为 `atan2(localRightSpeed, localForwardSpeed)`，观测维度仍 88。

评估：每 8 分钟从正式起点确定性跑一次全程。完赛且刷新纪录时自动保存 `best.pt`，导出 `exports/best_s{阶段}_XXmXXsXX.ksv` 与同名 `.actions.json`，若配置 `KART_WEBHOOK` 则推送。导出会在独立 Node 进程里重放整套动作；重放不能完赛时只保留 `.actions.json` 供排查，不写 `.ksv`、不更新 `best.pt`。

指标：`runs/<run>/metrics.jsonl`（每 update 一行：policy/value loss、entropy、KL、clip 比例、rollout/update 耗时、fps、模拟倍速、episode 回报）。状态：`runs/<run>/status.json`（看板读取）。检查点：`runs/<run>/ckpt.pt`（每 50 update）、`best.pt`。

## 观测（88 维）

- 车辆：速度、纵/横向/垂向速度、偏航角速度、侧滑角正余弦、相对赛道切线朝向正余弦、横向偏移、高度差、圈进度、圈数、终点剩余距离、末圈标志
- 资源：集气槽、氮气库存、氮气/漂移喷/起步喷生效与剩余（三者共用 boost 槽）、漂移状态/方向、小喷窗口、EX 槽与生效、赋能槽、发车窗口；起步喷激活态复用 boost 槽，观测仍 88 维
- 前瞻：4/10/20/35/55/85/120 m 七个中心线点的车体坐标 + 左右路宽
- 测墙：以赛道切线为基准的 7 条 45 m 射线
- 路面：车前 8 m 左/中/右 3 点路面类型
- 记忆：上一拍动作 one-hot（4+3+2+2+2）

## 与原生对齐

- 物理更新：每拍 8 次 `vehicle.update(now, snapshot, track)`（4 ms/次），原生时钟再切 2 ms 子步；未改任何碰撞/轮胎/漂移/氮气公式。
- 路线：`runOuterRoutePass` + 原生 gate 拓扑；圈数规则为原生 `route.lap > lapTarget` 结束。
- 起点：`resetRouteState` 位于起跑线，lap=0，第一次过线进入 lap 1；中途起步直接写入对应 section/lap/completedDistance。
- 按键：全部通过原生 `DrivingInputAccumulator` 的 key edge 驱动，无任何规则代按。

## 浏览器端闭环

用最终策略在原生游戏页面里实时决策（不是回放按键）：从 `app.session` 读车辆/赛道状态，按 88 维观测跑 Actor argmax，再通过 `app.input.setTouchAction` 注入。完整步骤与注意事项见 `新手启动提示词范式.md` 第六节。固定 slot 1 需要把当前影子的 `startSlot` 设为 0（同时写回 `ghostStore` 和 `session.ghosts`），否则玩家会落到 slot 0；页面必须保持前台，否则 rAF 被节流会导致接管过晚。页面模板已同步新观测（起步喷 boost 槽、侧滑角公式）。

2026-12-07 复核：早期“固定步长 4ms timer + 32ms 边界”的 10 局（均值 1:51.467、标准差 1.178s）是墙钟物理帧造成的时序抖动，**不是策略方差**，已作废（见 `新手启动提示词范式.md` 6.11）。可复现评测必须用确定性驱动：`tools/live-browser/policy-page.deterministic.template.js` + `tools/live-browser/deterministic-run.js`。驱动停掉 `presentationScheduler`，把 `performance.now` 换成逻辑时钟，每 4ms 推进一次真实游戏更新、每 32ms 决策、每 4 步渲染；首段 32ms 用 7 次更新对齐 headless 的首个 idle 4ms。`build.mjs` 会把 `env/deterministic-math.mjs` 内联进模板，使浏览器和 Node 使用同一份确定性 exp/atan2。

2026-12-07 浏览器/headless 逐位一致性已修复，两个根因：1) Node 22（V8 12.4）与 Chrome 158 的 `Math.exp`/`Math.atan2` 对部分输入相差 1 ulp，原生转向衰减每 2ms 调用 exp，1 ulp 在 1280ms 被悬架刚度放大；2) 浏览器把卡丁车动画状态写回 `runtime.animationSlot`，slot 2/4/5/6 时 `applyLongitudinalForce` 使用 `transAccelFactor=1.8597` 而不是 `boostAccelFactor=1.534`，headless 从未设置该槽。修复后 `env/kart-animation.mjs` 在每个 4ms 更新后复刻浏览器动画状态机，`env/deterministic-math.mjs` 提供跨引擎逐位相同的 exp/atan2。用旧 3497 拍动作回放，浏览器与修复后的 headless 在 3496 个 32ms 采样点上位置/速度逐位相同（覆盖 111.9s）。旧 best 的 111904ms 是在缺少 transAccelFactor 的物理里得到的；同一动作在修复后第 550 拍即 stalled，全程 456 个 wallTick。当前 best 策略在浏览器闭环的真实成绩是 **1:52.404（112404ms）、crashCount 8、boosterCount 23**；把这 3513 拍动作放进修复后的 headless，3512 个逐拍采样点逐位相同，crash/booster 同为 8/23（完赛时间标签差 8ms，是检测时钟差，不是轨迹差）。旧权重需要用修复后的 env 重新训练。

**改 env / 观测 / 动作 / 车辆数据之前，先按 `新手启动提示词范式.md` 6.14 的防重犯清单做回归**：核对浏览器每帧写入物理的字段（尤其是 `animationSlot`）、跨引擎数学是否走 `env/deterministic-math.mjs`、以及浏览器闭环动作在 headless 中是否逐拍一致。任何一项不通过，不要启动长训练，也不要把 headless best 当成真实游戏成绩。

**每次浏览器闭环必须注入 `tools/live-browser/action-overlay.js`**：右下角显示模型实际下发的方向/油门/Shift/Ctrl/X 按键，只读 `window.__kartPolicyRun.prev`，不影响输入。外部 OBS Input Overlay、KeyboardOverlay 监听系统键盘，看不到 `setTouchAction` 注入的动作。

计时跑必须先在 Ready 页面注入策略和插件，再从 Ready 开始新局；不要先跑再注入或中途 `restartRaceFromPause`，否则可能留下非干净车辆状态。排查工具：`tools/live-browser/diag-sampler.js`。

## 已知限制

- 该 torch 2.15.0 的 MPS 在 `Linear` 上报 `MPSNDArray arrayViewWithShape` 崩溃，因此使用 CPU；门槛 3 已实测排除。
- “松油门再重踩小喷”要求漂移产生真实侧滑（`oneSubstepDrift`）后进入原生 0.5 s 窗口；窗口未打开时重踩不会凭空产生小喷。同一窗口内二次重踩不会再次触发（原生 b50 一次性）；连续小喷要经过新的漂移周期，已由门槛 2 的 `continuous_drift_mini_boost` 覆盖，氮气+三段叠加的双重加速是原生 state 10。
- `.ksv` 最后补一帧过线姿态，使回放能完整播完；文件头圈速仍为精确值。
- KSV 的 x/y 编码比例是原生 `G6=10`（0.1 m 整数）；早期导出器误用 `G6=6`，ghost 会被压到真实坐标的 60%，在游戏里越跑越偏。该问题已修正，当前 `1:51.07` / `1:51.48` 的 `.ksv` 已按正确比例重新导出。
- 原生幽灵格式在帧最前面带 7 秒静止倒计时。`best_s2_01m51s07.ob.ksv` 是去掉这 7 秒的回放专用版，用于 OB 观看时时间条与幽灵位置对齐；`best_s2_01m51s07.ksv` 保留 7 秒，用于时间攻击里的幽灵。
- 训练内产生的 1:52.16 及更早动作日志在干净进程下不一定能复现完赛，相关 `.ksv` 已移到 `exports/_invalid-replay/`；最终干净评估的 1:51.07 / 1:51.48 稳定可复现。现在自动导出会先做干净进程重放校验，不能完赛的记录不会再被提升为 best。
- Windows 脚本（`.ps1`/`.bat`）是 Unix 脚本的镜像；loopback TCP worker 传输已在 macOS 实测（2185 env-steps/s，Unix 为 2410），PowerShell 脚本尚未在真实 Windows 机器上执行过。
- 训练 1.5 h + 8 h 的实际收敛程度取决于机器持续运行时间；看板与断点续训保证可随时停止/恢复。

## 许可证

本仓库暂未附加开源许可证。
