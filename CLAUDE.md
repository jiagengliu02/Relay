# Relay 工作规矩

本文件写给在 Relay 上工作的 Claude 会话，包括在别的电脑上接手的会话：那些会话看不到以前的对话，也读不到本机 `~/.claude` 里的 memory，所以用户定下的规矩都写在这里。项目本身是什么见 `README.md`。

## 用户定下的规矩

- **只改原语库。** System 0/1/2（SparseDrive、VLM 选择、验证器、执行监控）不改，验证器尤其不能改。
- **感知可以改**（例如扩大探测范围），但只能在 AgenticDriving 里加**默认关闭**的环境变量开关。
  - 新开关用新名字，不改已有开关的含义：正在跑的评测每次启动都会重新 import 这些文件。
- **不要往 AgenticDriving 里加回任何 primitive 逻辑。**
  - AgenticDriving（`/data/jiageng/AgenticDriving-main`）自带的 primitive 代码已在 12/15 原地删除：lane_bypass 的锁定、空档门、高精地图借道和倒回、道路封闭等待、执行时的借道豁免、高精地图换道。
  - 现在每个恢复候选都经 `materialize_recovery_primitive` 由 `relay/library/bridge.py` 回答。
  - 改前的文件备份在 `artifacts/agenticdriving_backup_1215/`、`artifacts/agenticdriving_backup_1216/`。
- **隔离测试原语（12/17 起的主要评测方式）。**
  - 把场景回放到选原语的那一刻，强制执行一个指定原语直到它自己结束；中间不调用 System 1，也不让 SparseDrive 接手。
  - 用户不同意为了看成功率去补全栈 A 组基线。全栈 `handover_eval` 只在最后做复核，不作为主要衡量。
- **修之前先定位失败片段。** 每个要修的失败都要落到具体帧，并对照 CARLA 记录（`repro_log.jsonl`）核实；不要凭经验取时刻。
- **不用问，直接跑。** 不需要请用户挑方案或批准下一次运行。多试几种方案、尽量多测，一个跑完就接下一个，直到找到好的方案。
- **git**：所有改动直接在 `main` 上，不开分支。只在用户要求时提交；只在用户要求时推送。
- **汇报**：
  - 用中文，结论先行，只给关键数字和待决事项；
  - 每个任务开始前先给预计时间；
  - 跑长任务时每 10 分钟汇报一次进度。

## 当前状态（12/21）

- 当前库：`artifacts/runs/iso/library/v0037`。
- 保留的里程碑版本（都在 git 里，路径虽然在被忽略的 `artifacts/` 下，但已强制加入）：
  - `library/v0000`：基线；
  - `artifacts/runs/iso/library/` 下的：
    - v0020：原地起步 + 幻影车，无助跑；
    - v0021：加助跑；
    - v0028：视线遮挡；
    - v0033：按速度的加速度包络；
    - v0037：当前。
- 其余 32 个中间版本备份在 `artifacts/runs/iso/deleted_versions_1221.tar.gz`（不在 git 里）。
- 到目前为止修的都是 `lane_bypass_left`（借对向车道绕过障碍）。v0037 的结果：

  | 场景 | 结果 |
  |---|---|
  | Base_ConstructionPedestrian_0012 | 成功，在对向车道约 4.0 s / 29 m |
  | Generalization_CustomObstacles_1029 | 3/4 成功，在对向车道 2.5 s；但出去前等了 128–134 s，1 次 150 s 内没出去 |
  | Base_CustomObstacles_0020 / 0021 / 0023 | 不超车，这是正确的：对向车流约每 7 s 一辆，没有足够的空档 |
  | Base_ConstructionPermutations_0015 | 退回，之后没有空档 |
  | Generalization 1015 / 1020 / 1021 | 不超车 |

  在 v0033/a/b/c、v0034、v0036、v0037 这些隔离运行里，没有一次碰撞是超车引起的。
- 还没解决的问题：
  1. v0033/v0034 在 1029 上有 4 次在交接后 18–25 s 就出去了；v0036/v0037 从没抓住过这个早空档，要等 77–141 s。原因还没查。
  2. 退回（retreat）时左前角伸进对向车道约 0.5 m。
  3. 1029 剩下的等待来自"来车按最坏加速度"的假设。要进一步缩短，需要放松这个安全标准（例如按每辆车实测的加速度预测），还没做。
- 详细过程和每一步的逐帧分析：`notes/1218_isolated_primitive.md`（按时间顺序的日志）。更早的教训：`notes/1216_repair_lessons.md`、`notes/1217_standoff_candidates.md`。

## 一轮修复的做法（隔离测试）

1. **选原语和场景。**
   - 隔离基线是 `iso_v0000`（非 brake 的 12 个场景）和 `iso_v0000_brake`（brake 的 21 个场景，上限 20 s），用 `library/v0000` 跑，每个场景 2 次。看结果：

     ```bash
     python3 tools/iso_report.py iso_v0000 iso_v0000_brake
     ```

   - 换一个原语来修时，从这里挑。基线里用到的非 brake 原语有：
     - `lane_bypass_left` ×10，即目前在修的；
     - `back_left`（ConstructionPermutations_0019：开出了但没回到车道）；
     - `creep`（ConstructionPermutations_0016：不适用，之后被撞）；
     - `wait`（Generalization_CustomObstacles_1028：结束了但没通过）。
   - 原语文件都在库目录里，一个原语一个 `.py`（`back.py`、`back_bypass.py`、`brake.py`、`creep.py`、`creep_back.py`、`lane_bypass.py`、`lane_change.py`、`swerve.py`、`three_point.py`、`wait.py`）。左右不分文件，`side` 是参数。
2. **定位失败。** 先用 `iso_report.py` 看原语怎么结束的、碰撞时它在哪一步。再用 `artifacts/carla/<eval>/…` 里的 `repro_log.jsonl`（CARLA 真实值）和 bridge 日志逐帧看：
   - bridge 日志里有 `<名字>@forced_scene` / `@cl_scene`，记的是原语拿到的场景，和每一步的转移和理由。
   - 要同时看原语的输入（感知）和 CARLA 真实值。12/16 的教训：只看真实值会把感知问题算到库头上。
   - 量本车在对向车道停留了多久：`python3 tools/occ_lane.py <运行目录>`。
     - 它从 repro_log 里取车身四角，按越过本车道左边线 0.3 m 以上来计。
     - 输出每一段的开始时间、时长、走过的距离和越线最深处。
     - 例：v0037 的 1029 r0 输出 `t 134.1+ 2.5 s, 28.9 m`，即交接后 134.1 s 出去，在对向车道停 2.5 s、走 28.9 m。
3. **建新版本。**
   - 把当前版本整个复制成下一个编号，例如 `cp -r artifacts/runs/iso/library/v0037 artifacts/runs/iso/library/v0038`，只改要修的原语。
   - 给新版本写测试 `tests/test_<原语>_iso_v00NN.py`，可以参照 `tests/test_lane_bypass_iso_v0037.py`。
   - 跑全部测试：

     ```bash
     /data/jiageng/envs/lead/bin/python -m pytest -q tests -p no:cacheprovider
     ```

     12/21 是 171 passed、43 skipped。注意默认的 fail2drive 环境里没有 pytest 和 torch。
   - 在 `notes/` 的日志里记一行：这个版本改了什么、为什么。
4. **在 CARLA 上隔离评测。** 下面的命令在 `/data2/jiageng/Relay` 下用 `python3`（`/data/jiageng/envs/fail2drive`）运行：

   ```bash
   E="--env LEADERBOARD_RADAR_RANGE_M=250 --env LEADERBOARD_RADAR_PPS=8000 --env RELAY_RADAR_FAR_LATERAL_M=40 --env RELAY_STATIC_MEMORY_AGE_S=20 --env RELAY_RADAR_OCCLUDERS=1 --env RELAY_RADAR_SEE_THROUGH=1"
   nohup python3 tools/primitive_eval.py --name iso_v0038 --lib artifacts/runs/iso/library/v0038 \
     --cases Generalization_CustomObstacles_1029:lane_bypass_left,Base_ConstructionPedestrian_0012:lane_bypass_left \
     --repeats 4 --max-s 150 $E --slots 0:30000,6:31500,1:32500,3:33500 > iso_v0038.log 2>&1 &
   echo $! > iso_v0038.pid
   ```

   - `$E` 是 v0028 以来用的感知开关：雷达 250 m、遮挡和透视。`primitive_eval.py` 的 `DEFAULT_ENV` 另外默认开着闭环执行和几个感知修正。
   - `--cases` 的格式是 `场景:原语1+原语2,...`。原语写 `auto` 表示用源运行当时提交的那个。
   - 回放源是 `v0000_full200_opus55med_1204_231732`（`artifacts/carla/` 下），接管点是它提交恢复的那一步。
   - 结果在 `artifacts/handover/<name>/results.jsonl`，看法：

     ```bash
     python3 tools/iso_report.py <name>
     ```

   - 同一个 `--name` 下，已完成的（场景, 原语, 第几次）会跳过。换了库就要换名字。
   - 成功要用严格判据：`strict=True`，即无碰撞、过了障碍并回到车道。
   - 每改一版，都要把之前成功的场景（0012、1029）和应当不超车的场景（0020、0021）一起复查，防止回退。
5. **全栈复核（可选，最后做）：** `tools/handover_eval.py --a <旧库> --b <新库>`。结果分三组看：
   - 目标组；
   - 泛化组；
   - 回归组：其他类别里原本成功、并且用到被改原语的路线。

   这是 12/15–12/17 的旧流程。它还配有 `tools/evolve.py` 的代理仿真演化，现在不是主线。

## CARLA 运行

- **并发 6–8 个槽。**
  - 槽写成 `GPU:端口`，例如 `0:30000`。各槽端口至少相隔 500，因为 TM 端口是 rpc+200。
  - 12 个槽约 25% 的运行会因 CARLA 超时（300 s）没出结果，24 个槽会让整台机器过载。
- **显存。** 每个槽约 6 GB。先用 `nvidia-smi` 看剩余显存，在显存允许的范围内把 8 张卡都用上。不碰其他用户或其他会话的进程。
- **停止运行。**
  - 只按自己保存的 pid / pgid 结束进程，例如启动时写的 `*.pid`，以及运行目录里的 `eval.pgids`、`vlm.pgids`、`carla.pgids`。
  - **绝不要**用 `pgrep -f` / `pkill -f` 去匹配脚本名：调用它的 shell 命令行里含有同样的字符串，会把自己也杀掉。
  - 停掉以后先用 `ss -ltnp` 看这些槽的端口（rpc 和 rpc+200）有没有被残留进程占着，清干净再重新启动。否则下一轮每个运行约 3 s 就会失败，报 "port … already in use"。
  - 全栈 `handover_eval` 的启动脚本 `start_carla.sh` 停服务器要带 `stop` 参数，不带参数反而会启动服务器。
- **改正在被使用的文件时要原子替换。**
  - 适用于 CARLA 运行启动时 import 的代码（`relay/library/*.py` 由每个运行的 sitecustomize 加载）和正在执行的 shell 脚本。
  - 做法：先在别处写好、确认能 import，再用 `mv` 一步替换。不要 `sed -i`，也不要分两步改。
  - 改完后在运行目录里 grep `Error in sitecustomize`，命中的运行要重跑。
- **世界设置。** 回放用旧的世界设置（`old_world`），因为源运行就是在旧设置下跑的。CARLA 服务器的 HOME 指向 `carla_config/home`，里面的 `Engine.ini` 关掉了异步加载和流式加载，已在 git 里。

## 在别的电脑上接手

以下东西不在 git 里，要在新电脑上用同样的路径访问到，否则需要用环境变量改路径（见 `relay/paths.py`）：

- **AgenticDriving**：`/data/jiageng/AgenticDriving-main`，可用 `AGENTICDRIVING_ROOT` 改路径。
  - 隔离评测依赖其中**未提交**的改动和文件，包括：
    - `adapters/carla_agent/` 下的 `prefix_handover_agent.py`、`control_replay_agent.py`、`repro_log.py`；
    - `perception_helper.py` 和 `agenticdriving_carla_helper.py` 里的感知开关（`RELAY_PERCEPTION_*`、`LEADERBOARD_RADAR_*`、`RELAY_RADAR_*`）；
    - `agenticdriving/vlm/claude_cli.py`、`answer_replay.py`。
  - 所以新电脑必须用这份工作目录本身，不能重新 clone。
- **数据**：
  - `artifacts/`（约 20 GB）里有源运行 `artifacts/carla/v0000_full200_opus55med_1204_231732`、它的恢复片段索引 `artifacts/sources/carla_v0000_full200_opus55med_1204_231732/segments.jsonl`，以及历次评测结果；
  - E0 失败索引在 AgenticDriving 的 `output/paper_experiments/01_main/fail2drive/sparsedrivev2_related_run` 下，可用 `RELAY_E0_RUN` 改路径。
- **CARLA**：`/data/jiageng/f2d_carla`（`CARLA_ROOT`）。Fail2Drive：`/data/jiageng/fail2drive`（`FAIL2DRIVE_ROOT`）。
- **Python 环境**：
  - `/data/jiageng/envs/fail2drive`：评测；
  - `/data/jiageng/envs/lead`：测试。
- **写死的路径**：`tools/build_review.py` 里的 `/home/jiageng/bin/ffmpeg`；`relay/paths.py` 里的 `RELAY_EXAMPLE`。
- **推送 GitHub**：本机仓库配置了 `core.sshCommand`，用 `~/.ssh/ljg02`（账号 jiagengliu02），推送地址是 SSH。新电脑如果不是同一个 home 目录，需要自己配。
- **两台电脑同时跑时**：
  - 先约定库版本号和评测名的前缀，例如一台从 v0100 起编号，避免两边都建 v0038、互相覆盖结果目录；
  - CARLA 端口只在各自机器上占用，不冲突。
