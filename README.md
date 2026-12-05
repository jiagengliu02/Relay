# Relay

[English](README.en.md)

DriveRSI 的**演化期**代码：修复驱动执行器 (AgenticDriving) 的恢复原语库。推理期代码在 `/data/jiageng/AgenticDriving-main`，本仓库只读取它，不修改它。

## 做什么

推理时，System 2 从一份**原语库**里选一个恢复动作（creep、lane_bypass…），System 0 负责执行。Relay 在两次运行之间改进这份库：

1. **找失败**：用当前的库重跑历史失败场景，失败场景来自 0923 正式运行。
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
│   │   ├── trace.py  segments.py         读 0923 日志，区分计划错还是执行没跟上
│   │   ├── vehicle.py  calibrate.py  validate.py   车辆模型、用 CARLA 日志标定、在 Route 21 上验证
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
│   ├── eval/               restored 对比、child 实验、对照基线
│   └── e0/                 整理 0923 运行的结果与失败
├── tools/                  命令行入口
│   ├── evolve.py  evaluate.py  confirm_carla.py
│   └── plot_library.py  replay_failures.py
├── tests/                  pytest
└── artifacts/              运行产物 (不进 git)
```

## 怎么跑

```bash
# 测试
/data/jiageng/envs/lead/bin/python -m pytest -q tests -p no:cacheprovider

# 一次性准备：整理 0923 失败、标定并验证车辆模型
python -m relay.e0.index
python -m relay.sim.calibrate
python -m relay.sim.validate

# 演化 (产物在 artifacts/runs/<name>/：各版本库、账本、修复器)
python tools/evolve.py --name demo --rounds 2 --proposer grid

# 评测
python tools/evaluate.py restored --name demo
python tools/evaluate.py child    --name demo

# CARLA 确认：prepare 只写文件，launch 必须带 --yes
python tools/confirm_carla.py prepare --name demo
```

`--proposer claude` 需要 `anthropic` SDK 和 API key。CARLA 确认需要 GPU、CARLA 和 API key。

## 现状

- 已跑通：完整演化链和评测链，在简化仿真上用固定改动表、0923 真实失败场景跑过 2 轮。
- 未执行：编码模型的真实调用；任何 CARLA 运行；bridge 只用手工构造的输入验证过。
- 已知问题：装上的修复大多只是收窄参数范围；范围策略退化为几乎立即停止；还不能在已有原语的图里增删步骤或边。
