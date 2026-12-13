# KartSimRL2 交付报告

生成时间：2026-12-06 01:25（Asia/Shanghai）
最后更新：2026-12-06 06:10（门槛复测、峰值内存、自动导出校验、Windows 传输补齐）

## 1. 环境自检

| 项目 | 实测 |
|---|---|
| 操作系统 | macOS 14.5 (23F79), arm64 |
| 机型 | MacBookAir10,1（Apple M1） |
| CPU | 8 核（4 性能 + 4 能效） |
| 内存 | 8.0 GB |
| 磁盘可用 | ~46 GB |
| Node.js | v22.22.0（`~/.nvm/versions/node/v22.22.0/bin/node`） |
| Python | 3.13.1（venv：`KartSimRL2/.venv`） |
| PyTorch / NumPy | 2.15.0 / 2.5.5 |
| 原生 KartSim | `../KartSim`，commit `b506105`，未修改任何文件 |
| MPS | 不可用：该 torch 版本 Metal `Linear` 崩溃（`NSInvalidArgumentException MPSNDArray arrayViewWithShape`），固定用 CPU |

## 2. 三道门槛

### 门槛 1 · `.ksv` 导出与回放：通过

命令：

```bash
node --import ./env/register-raw.mjs --import tsx tools/autopilot.mjs --episodes 1 \
  --out data/gate1/autopilot-actions.json
node --import ./env/register-raw.mjs --import tsx tools/gate1.mjs \
  data/gate1/autopilot-actions.json data/gate1/autopilot.ksv
```

| 检查项 | 结果 |
|---|---|
| 同一 32 ms 动作序列重放两次 | 6557 拍逐位一致（位置/四元数/status），`.ksv` 字节完全一致 |
| 原生 `decodeKsvFile` | 成功；v12、KRData(zlib level9 + XOR)、2170 帧 |
| 文件头圈速 | 209824 ms（与重放完赛时间一致） |
| 回放 100 ms 采样过线 | 209900 ms，偏差 +76 ms |
| 量化位置误差 | 最大 0.84 m |
| 动作序列落盘 | `data/gate1/autopilot-actions.json` |
| 报告 | `data/gate1/autopilot.gate1.json` |

### 门槛 2 · 全按键物理生效：8/8 通过

命令：`node --import ./env/register-raw.mjs --import tsx tools/gate2.mjs`（报告 `runs/gate2.json`）

| 按键 | 实测 |
|---|---|
| 左右同按 | 原生累加器同时保持左右键；`both → 单侧` 可快拉翻转 rawSteer |
| 刹车 | 121.9 → 62.2 km/h（1 s），明显强于松油门滑行 |
| 松油门再重踩小喷 | 漂移产生真实侧滑后进入 0.48 s 窗口；forward-up/down → physicsState=2，53.0 → 68.6 km/h |
| 连续两次漂移小喷（连喷） | 两个漂移周期各重开 0.48/0.49 s 窗口，均触发 state=2，53.0 → 68.6 / 48.6 → 65.9 km/h |
| 普通氮气 | 槽位 2→1，state=3，116.8 → 134.9 km/h |
| 三段/迅加速 | 立即生效，116.8 → 171.0 km/h（对照 134.4） |
| 氮气约 1 s 后叠三段 | 双喷 state 10 中叠 EX：192.3 → 223.5 km/h（纯氮气 211.6） |
| 起步喷 | 发车窗口内按油门触发原生起步加速 |

### 门槛 3 · 本机最优并发：4 进程 × 3 环境，CPU，torch 线程 1

命令：`.venv/bin/python -m kartrl.benchmark --updates 6 --rollout 128`（报告 `runs/benchmark.json`）

| 进程×环境 | torch 线程 | 整链 fps | 模拟倍速 | Update 占比 | 峰值内存 |
|---|---|---|---|---|---|
| 1×4 | 2 | 1738 | 55.6× | 16% | 1.23 GB |
| 2×4 | 2 | 3521 | 112.7× | 26% | 1.49 GB |
| 2×5 | 2 | 3347 | 107.1× | 27% | 1.21 GB |
| 3×3 | 1 | 2532 | 81.0× | 30% | 0.72 GB |
| 3×4 | 1 | 3493 | 111.8× | 29% | 0.75 GB |
| 3×5 | 1 | 3924 | 125.6× | 31% | 0.74 GB |
| 4×2 | 1 | 3372 | 107.9× | 25% | 0.86 GB |
| **4×3** | **1** | **3993** | **127.8×** | **28%** | **0.91 GB** |
| MPS | — | — | — | — | 崩溃，排除 |

内存门槛 8 GB × 70% = 5.6 GB，全部组合均通过；正式 9.5 h 挂机实测峰值 1999.1 MB（阶段 1）/ 2090.5 MB（阶段 2），含 Python + 4 个 Node 物理进程。

## 3. 正式挂机

- 启动：`bash scripts/launch_overnight.sh`（double-fork + setsid 脱离终端；日志 `logs/overnight.log`）
- 阶段 1：1.5 h，12 环境，`4×3`，奖励含满管气 +100
- 阶段 2：8 h，自动加载阶段 1 `best.pt`（无则 `ckpt.pt`），清零收气奖励，LR 3e-4→5e-5，entropy 0.01→0.003
- 评估：每 8 分钟起点确定性一次；刷新纪录即保存 `best.pt` 并导出 `exports/best_s?_XXmXXsXX.ksv` + `.actions.json` + `.validation.json`。导出在独立 Node 进程重放整套动作，不能完赛时只保留 `.actions.json`，不写 `.ksv`、不更新 `best.pt`。
- 断点：每 50 update 保存 `ckpt.pt`（模型、Adam、观测归一化、阶段已用时长、best）
- 实时状态：`runs/latest.json` 指向当前 run，`runs/<run>/status.json` / `metrics.jsonl`

启动后约 2 分钟实测：entropy 4.56→3.65，无报错；9.5 h 全程阶段 1 平均 5180 fps、阶段 2 平均 5415 fps，峰值内存 1999.1/2090.5 MB。

## 4. 看板

- 地址：`http://172.20.10.3:8791`（绑定 0.0.0.0，手机同 Wi-Fi 可开）
- 端口偏差：配置区 8790 已被本机原生 KartSim 集群服务 `kart-data` 占用（返回 `CLUSTER_KEY_INVALID`），未动该服务；看板改用 8791。`DASHBOARD_PORT=8790` 可覆盖（需先释放端口）。
- 刷新：30 秒；深色竖屏；显示阶段、已运行、模拟倍速、历史最快、最近评估与碰撞拍数、最新 `.ksv` 下载。

## 5. 常用命令

```bash
cd .

bash scripts/status.sh                         # 当前 run + 状态
tail -f logs/overnight.log                     # 两阶段调度日志
tail -f runs/<run>/stage1.log                  # 训练日志
tail -f runs/<run>/stage1/metrics.jsonl        # 逐 update 指标
bash scripts/stop_training.sh                  # 停止训练 + 看板 + worker

# 导出纪录（评估自动完成；也可手工重放已有动作序列）
.venv/bin/python -c "..."                      # 训练内部自动调用
node --import ./env/register-raw.mjs --import tsx tools/export-ksv.mjs \
  exports/best_s2_01m51s07.actions.json exports/best_s2_01m51s07.ksv
# 浏览器端策略闭环（非回放）：见 新手启动提示词范式.md 第六节，最终模型实测 1:52.051
```

Windows（PowerShell）：`scripts\launch_overnight.bat` 启动，`powershell -File scripts\stop_training.ps1` 停止；worker 自动走 127.0.0.1 临时 TCP 端口（`KART_WORKER_TRANSPORT=tcp`）。TCP 路径已在 macOS 实测（2185 env-steps/s，Unix 2410），PowerShell 脚本尚未在真实 Windows 上执行。

## 6. 与范式文档的差异

1. 看板端口 8790 → 8791（8790 被原生集群服务占用，未终止用户进程）。
2. MPS 被实测排除，正式训练用 CPU（文档允许按门槛 3 实测自动选择）。
3. “松油门再重踩小喷”需先有真实侧滑/碰撞产生的原生 0.5 s 窗口；窗口不存在时不会凭空触发。同一窗口内二次重踩不会再次触发（原生 b50 一次性），连续小喷需要新的漂移周期，已由门槛 2 的 `continuous_drift_mini_boost` 验证；氮气+三段叠加的双重加速是原生 state 10。
4. `.ksv` 在 100 ms 网格末尾补一帧实际过线姿态，使回放能播过终点；文件头圈速仍为精确毫秒值。
5. 阶段 2 若无阶段 1 完赛纪录（`best.pt` 不存在），按文档“断点续训不清零”的要求改用最新 `ckpt.pt` 继续。

## 7. 2026-12-06 补齐项

| 原缺口 | 现状 |
|---|---|
| 训练启动分布实际为 100% 中途 | `sampleSpawn(2)` 实现 25% 起点 / 75% 中途；worker 自动重置与 trainer 均改用 mode 2，2000 次抽样 26.35% 起点（采样噪声内）。现有 1:51.07 权重仍由旧分布训练，需重训才能受益。 |
| 门槛 2 缺连续小喷 | 新增 `continuous_drift_mini_boost`（两个漂移周期），8/8 通过 |
| smoke 不导出 `.ksv` | smoke 末尾用 `autopilot-actions.json` 导出 `.ksv` 并跑 gate1 校验；本轮 `runs/smoke-20261206-140333/smoke.ksv` 22419 字节，gate1 全项通过 |
| 无 Windows 支持 | worker 支持 loopback TCP（argv 第 6 位 transport），`pool.py` 在 Windows 自动选 tcp；新增 `run_overnight.ps1`、`launch_overnight.bat`、`stop_training.ps1`；TCP 已在 macOS 实测 |
| 自动导出的历史记录不可复现 | `export-ksv.mjs` 对未完赛重放写 `finished:false` 报告并退出 3；`train.py` 只在导出成功后更新 best/checkpoint/webhook。坏日志 `best_s2_01m52s16` 实测被拒绝，好日志 `best_s2_01m51s07` 逐字节复现 |
| 侧滑角 / 起步喷激活态 | 侧滑角改为 `atan2(localRightSpeed, localForwardSpeed)`；起步喷并入现有 `boost_active`/`boost_remaining` 槽（physicsState 1/3/4），观测维度仍 88，旧权重可加载；第二次训练已启动 |

## 8. 第二次 9.5 h 训练（2026-12-06 14:16 启动）

- run：`runs/overnight-20261206-141630`（阶段 1 1.5 h → 阶段 2 8 h，4×3 CPU）
- 训练分布：25% 起点 / 75% 中途（`mode=2`）；评测仍 100% 起点
- 观测：起步喷激活态并入 `boost_active` 槽，侧滑角公式对齐范式；维度仍 88
- 旧 `exports/best_*` 已备份到 `exports/archive-pre-retrain-20261206/`，新自动导出写回 `exports/best_*`
- 旧 1:51.07 权重由旧 0/100 分布训练，结果不可直接等价比较

## 9. 关于“Python 打开错误”弹窗

门槛 3 期间为了让 MPS 组合参与实测，曾在隔离子进程中探测 `torch` 的 Metal `Linear`。该 torch 2.15.0 在该 M1 上必定抛 `NSInvalidArgumentException`，于是 macOS 弹出了 3 次 “Python 退出/意外终止” 系统弹窗（DiagnosticReports 01:05 ×2、01:17）。这是被隔离的探测子进程，不是训练进程；`.venv/bin/python` 本身正常（`import torch`、训练、断点、评估均通过）。现已移除 MPS 探测并固定排除 MPS，后续不会再弹窗；当前训练进程自 01:22 起持续运行，无新崩溃报告。
