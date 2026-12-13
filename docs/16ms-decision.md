# 16 ms 决策分支（2026-12-08）

## 边界

- 32 ms 版本保留在 `master`（提交 `b8a3dc2`）和 Gitee 快照；本分支只做决策频率参数化，不改物理、观测、奖励或动作空间。
- 训练仍是纯 PPO、从零学习，不使用真人按键数据。
- 默认决策间隔仍是 **32 ms**；只有显式设置 `KART_DECISION_MS=16`（Node）或 `--decision-ms 16`（Python）才切到 16 ms。
- 16 ms = 62.5 Hz 决策，每次决策执行 4 次 4 ms 物理更新；32 ms = 31.25 Hz，每次 8 次。物理子步仍是原生 2 ms，未改任何公式。

## 参数化改动

| 位置 | 改动 |
|---|---|
| `env/env.mjs` | `DECISION_MS` 读 `KART_DECISION_MS`（默认 32，必须是 4 的倍数）；`UPDATES_PER_DECISION = DECISION_MS / 4` |
| `python/kartrl/train.py` | 新增 `--decision-ms`；eval 最大步数按 288 s 换算；config/status/导出动作日志写入 `decisionMs`；完赛标签按 `steps × decision_ms` |
| `python/kartrl/benchmark.py` | 新增 `--decision-ms`；`simX` 按所选间隔计算；报告写 `decisionMs` |
| `tools/autopilot.mjs` | 最大步数按 288 s 换算；动作日志写 `decisionMs` |
| `tools/export-ksv.mjs` | 动作日志的 `decisionMs` 与环境间隔不一致时拒绝导出 |
| `tools/live-browser/build.mjs` + 三个模板 | `__DECISION_MS__` 注入；页面暴露 `DT` |
| `tools/live-browser/deterministic-run.js` | `DT`/`PER_DECISION` 动态；首段 `PER_DECISION - 1` 次更新；决策时间戳 `decision × DT`；240 s 上限按 `DT` 换算；记录逐决策完整 trace |
| `scripts/smoke.sh` | 接受 `KART_DECISION_MS`，传入 `--decision-ms`，16 ms 使用 `data/gate1/autopilot-actions-16ms.json` |
| `scripts/run_overnight.sh` | `DECISION_MS`/`KART_DECISION_MS`；16 ms 默认 `rollout 512`、`gamma 0.9975`、`3×5`；两阶段 LR/entropy 可分别配置 |

## 门槛结果（16 ms）

### 门槛 1：`.ksv` 导出与回放

命令：

```bash
KART_DECISION_MS=16 node --import ./env/register-raw.mjs --import tsx \
  tools/gate1.mjs data/gate1/autopilot-actions-16ms.json data/gate1/autopilot-16ms.ksv
```

| 项目 | 结果 |
|---|---|
| 同一 16 ms 动作序列两次重放 | 13134/13134 拍逐位一致，`.ksv` 字节完全一致 |
| 原生 `decodeKsvFile` | 成功，2174 帧 |
| 文件头圈速 / 回放过线 | 210144 ms / 210200 ms，偏差 +56 ms |
| 量化位置误差 | 最大 0.43 m |
| 完赛判定 | `finished=true`，0 wallTick |

### 门槛 2：全按键物理生效

命令：`KART_DECISION_MS=16 node --import ./env/register-raw.mjs --import tsx tools/gate2.mjs`

8/8 通过：左右同按、刹车、松油门重踩小喷（窗口 0.498 s，state 2，54.7→66.8 km/h）、连续两次漂移小喷、普通氮气、三段、氮气后叠三段、起步喷。

门槛 2 的时长型 tick 已改成按毫秒换算（`ticks(ms)`），32 ms 下数值与旧版完全一致；单拍边沿按键保持 1 拍。

### 门槛 3：并发与内存

命令：

```bash
PYTHONPATH="$PWD/python" .venv/bin/python -m kartrl.benchmark \
  --decision-ms 16 --updates 6 --rollout 128
```

最优 **3 进程 × 5 环境**：5872.6 决策/秒 = **94.0×** 实时，update 占 36%，峰值约 **1.96 GB**（门槛 5.6 GB）。32 ms 的 4×3 是 127.8×；16 ms 每次决策固定开销更大，模拟吞吐约为 32 ms 的 74%。

### 冒烟

`KART_DECISION_MS=16 bash scripts/smoke.sh` 全流程通过：阶段 1、断点续训、阶段 2 初始化、`.ksv` 导出与 gate1 校验。导出 13134 拍、210144 ms、2174 帧、+56 ms、0.43 m，gate1 全部 criteria=true（含新增 `replayFinished`）。报告：`data/gate1/smoke-16ms.gate1.json`。

`env/smoke-env.mjs` 在 16 ms 与 32 ms 下各跑 2 局随机动作到终止，无异常；`16 ms` 首局 2452 拍、次局 534 拍，`32 ms` 首局 1110 拍、次局 666 拍（随机策略都会 stalled，这是预期）。

## 浏览器 / headless 一致性（16 ms）

用 32 ms best 权重（`runs/finetune-fixed-env-20261207/best.pt`）构建 16 ms 确定性页面，在计时挑战 Ready 闭环跑一局；再把浏览器 `actionLog` 放回 headless `env.step` 逐拍比较。

| 项目 | 结果 |
|---|---|
| 浏览器完赛 | 102624 ms（1:42.624），6415 拍 |
| 碰撞 / 氮气 | 0 / 24 |
| headless 重放 | 102632 ms；碰撞 / 氮气 0 / 24 |
| 逐拍采样点 | 6416 个（含终点），`firstDiff = null` |
| 比较字段 | x/y/z、speed、localForward、localRight、physicsState、nitro、instantGauge、animationSlot |
| 终点状态 | 位置/速度/animationSlot 完全相同 |
| 完赛时间差 | 8 ms，浏览器表现帧 vs headless 物理帧的检测标签差 |

证据：`data/parity/16ms.actions.json`、`data/parity/16ms.parity.json`。

结论：16 ms 决策下浏览器与 headless 仍是同一条逐位轨迹，满足 6.14 的闭环回归要求。

## 32 ms 夹具修复

`data/gate1/autopilot-actions.json` 是 2026-12-06 在修复前物理下生成的化石动作；在当前物理里第 1514 拍（48.448 s）就 `stalled`，不能再用作门槛 1 夹具。已用当前 `autopilot.mjs` 重新生成：

- 32 ms：6570 拍、210240 ms、0 wallTick、0.85 m
- 16 ms：13134 拍、210144 ms、0 wallTick、0.43 m

## 16 ms 训练配方

`scripts/run_overnight.sh` 在 `DECISION_MS=16` 时的默认值：

- 并发：`--workers 3 --envs-per-worker 5`（15 环境，门槛 3 实测最优）
- `rollout 512`、`gamma 0.9975`：与 32 ms 的 `rollout 256`、`gamma 0.995` 保持相同的 8.192 s 回报视野
- `gae_lambda 0.95`（不随间隔改）
- 阶段 1：`LR 3e-4 → 1e-4`，`entropy 0.01 → 0.005`
- 阶段 2：`LR 1e-4 → 3e-5`，`entropy 0.005 → 0.003`

启动：

```bash
DECISION_MS=16 STAGE1_HOURS=2 STAGE2_HOURS=18 bash scripts/launch_overnight.sh
```

训练日志 `logs/overnight.log`，看板 `http://<本机局域网IP>:8791`，当前 run 在 `runs/current-run.txt`。
