# Relay

[English](README.en.md)

DriveRSI 的**演化期**代码：修复驱动执行器 (AgenticDriving) 的恢复原语库。推理期代码在 `/data/jiageng/AgenticDriving-main`，本仓库只读取它，不修改它。

## 做什么

推理时，System 2 从一份**原语库**里选一个恢复动作（creep、lane_bypass…），System 0 负责执行。Relay 在两次运行之间改进这份库：

1. **评测 + 找失败**：在 CARLA 里评测当前库（`relay.paths.EVAL_RUN`，默认 E0000：v0000 在 hard-10 上），再逐 episode 诊断：场景 → 应该怎么做 → 失败事件（按 library / bridge / harness 归因）→ 聚类。
2. **调查**：对每个失败，编码模型提出带可检验预测的改动，候选由排序器排序，每个失败最多试 B 次。
3. **排练**：改动先作用在库的草稿上，参数范围重新调整，然后改前和改后用同一批 seed 对比。
4. **装入**：预测应验、目标变好、其他场景没变差、代价没增加，四条都满足，草稿才成为库的下一个版本。
5. **记账、更新**：每次尝试都写进账本；一轮结束后从账本重新学修复器（排序器、范围策略、诊断经验）。

这里有两个对象在演化：**库**越修越好；**修复器**越来越会修。

## 关键概念

- **原语 = 图**。一个原语一个 `.py` 文件：步骤（Python 函数）之间用带条件的边相连；`PARAMS` 是内部常数；`ARGS` 是留给 System 2 现场选的参数，各带一个允许范围。左右方向是参数，不拆成两个原语。
- **能做的改动**：改常数、重写条件、重写步骤、新增原语、只改参数范围。
- **简化仿真 (proxy)**：一个按 CARLA 标定的车辆模型加上移植过来的 System 0，用来做演化期的全部判断。原语只读**感知到的场景**；**真实场景**只用来判定有没有撞上。
- **CARLA**：只用来确认结果和产出论文数字，通过 `bridge` 让 AgenticDriving 改用本库的原语。
- **账本**：每次试验记录（失败, 当时的证据, 选了哪个改动, 结果），先记录选择再执行，保证事后不能改写。

## 代码结构

```
Relay/
├── library/v0000/          初始原语库，一个原语一个文件
│   ├── creep.py  creep_back.py  lane_bypass.py  lane_change.py  swerve.py
│   └── back.py   back_bypass.py three_point.py  brake.py        wait.py
├── relay/
│   ├── library/            原语本身
│   │   ├── spec.py           原语、参数、边的定义
│   │   ├── execute.py        把原语的图展开成计划轨迹
│   │   ├── rollout.py        底层运动操作 (drive / stop / follow / merge / shift)
│   │   ├── scene.py          场景与查询 (前方空距、车道阻挡、侧向空间)
│   │   ├── store.py          库的版本：草稿、装入、回退
│   │   └── bridge.py         推理侧接入：替换 AgenticDriving 生成原语计划的函数
│   ├── sim/                "装上这个库，这个场景会怎样"
│   │   ├── layout.py  outcomes.py         评测 run 的目录布局 (legacy / v2)；路线结果
│   │   ├── trace.py  segments.py         读评测日志，区分计划错还是执行没跟上
│   │   ├── vehicle.py  calibrate.py      车辆模型、用评测 run 的 CARLA 日志标定（完成的路线拟合，失败的路线检验）
│   │   ├── system0.py                    System 0 控制器移植
│   │   ├── scenes.py  cases.py  synthetic.py       重建场景；一个"可重跑单位"的定义
│   │   ├── proxy_env.py                  单次仿真闭环 (计划 → 控制 → 车 → 条件)
│   │   ├── runner.py                     批量并行、seed 配对、打分
│   │   └── carla_runner.py               CARLA 确认 (准备 / 启动 / 判定)
│   ├── structure/          结构演化
│   │   ├── cluster.py        收集失败并分组
│   │   ├── tools_q.py  probe.py   诊断工具
│   │   ├── candidate.py  edits.py 候选改动及其应用和安全检查
│   │   ├── proposer.py  claude.py 提改动：固定表 (无模型) / 编码模型
│   │   └── ranker.py         排序器
│   ├── range/              参数范围演化：环境、策略网络、PPO
│   ├── rehearsal/          成对排练、装入判定、"修好一部分"的判定
│   ├── ledger/             账本
│   ├── repairer/           修复器 = 诊断经验 + 排序器 + 范围策略；refit
│   ├── loop/               round.py 一轮；investigate.py 调查一个失败
│   ├── diagnose/           CARLA 评测诊断：场景 → 应该怎么做 → 失败事件 → 聚类
│   │   ├── evidence.py       取证 (结果、System 2 决策、commit 时间线、关键事件、碰撞定位、按仿真时间抽帧)
│   │   ├── agent.py          经 claude CLI (当前账号) 隔离调用编码模型，只读工具 + 取证命令，保存完整对话
│   │   ├── run.py            逐 episode 诊断 + 聚类 + failures.jsonl + manifest
│   │   └── prompts/          诊断与聚类 prompt、示例 (0015)
│   ├── harness/            推理侧补充：claude_cli System 2 backend (经 bridge overlay 注入)
│   ├── eval/               restored 对比、child 实验、对照基线
├── tools/                  命令行入口
│   ├── evolve.py  evaluate.py  confirm_carla.py
│   └── plot_library.py  replay_failures.py
├── tests/                  pytest
└── artifacts/              运行产物 (不进 git)
```

## 怎么跑

```bash
# 测试
/data/jiageng/envs/fail2drive/bin/python -m pytest -q tests -p no:cacheprovider

# 数据来源：一次 CARLA 评测 run (relay/paths.py: EVAL_RUN / EVAL_ID / HARNESS_CONFIG，可用环境变量
# RELAY_EVAL_RUN / RELAY_EVAL_ID 换成别的评测)。一次性准备：在它的日志上标定 proxy 车辆模型
python -m relay.sim.calibrate

# 演化 (产物在 artifacts/runs/<name>/：各版本库、账本、修复器)；样例 = 评测里每次 commit 的 maneuver，
# 带上最新诊断的 cluster
python tools/evolve.py --name demo --rounds 1 --proposer grid
python tools/replay_failures.py          # proxy 能复现多少评测里的 maneuver (覆盖报告)

# 评测
python tools/evaluate.py restored --name demo
python tools/evaluate.py child    --name demo

# CARLA 确认：prepare 只写文件，launch 必须带 --yes
python tools/confirm_carla.py prepare --name demo

# CARLA 评测某个库版本 (SparseDriveV2 + Opus 5.5 medium 经 claude CLI)
python tools/confirm_carla.py baseline --library library/v0000 --config configs/sparsedrivev2_opus55_medium_cli.yaml \
    --gpus 0 6 --instances-per-gpu 2 --episodes <...>
python tools/confirm_carla.py launch --job artifacts/carla/<run>/relay_job.json --yes

# 诊断评测结果 (迭代第 2 步：找失败并聚类)，产物在 <run>/diagnosis/<eval>_<model>_<effort>_<time>/
python tools/diagnose.py --run artifacts/carla/<run> --eval-id E0000 --library v0000
```

`--proposer claude` 需要 `anthropic` SDK 和 API key。CARLA 确认需要 GPU、CARLA 和 API key。

## 现状

- 已跑通：v0000 在 CARLA 上的评测 E0000（10 个难例，SparseDriveV2 + Opus 5.5 medium）；对 E0000 的 Opus 诊断与聚类；proxy 在 E0000 上的标定；测试全部通过（1 个已知 xfail：proxy 的 TTC 与 harness 在 0024 第 225 帧不一致）。
- 未执行：在 E0000 样例上的演化轮次；v0001 的 CARLA 确认。
- 已知问题：harness 开环执行库的计划，原语的 guard / interrupt 边在 CARLA 里从不重新评估，而 proxy 会评估，proxy 预演会偏乐观。
- 已知问题：装上的修复大多只是收窄参数范围；范围策略退化为几乎立即停止；还不能在已有原语的图里增删步骤或边。
