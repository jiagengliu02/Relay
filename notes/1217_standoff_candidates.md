# 12/17 Standoff repair: candidates and evidence

## Diagnosis (custobs_r2 Base, arm A, v0000; `tools/locate_standoff.py`)

- 39 failures: 31 standoffs (13 standoff_collision, 18 standoff_stalemate), 5 blocked_in_lane, 2 prop_collision, 1 vehicle_collision.
- Standoff: the ego sticks out into the opposing lane (in 9/13 traced runs SparseDrive drove it there),
  an oncoming car stops nose to nose about 6 m ahead, and neither moves. The recovery at the onset
  mostly ended in the candidate-stack ERROR (fixed in the bridge 12/17).
- Squeezing forward is not possible: in almost every stalemate the blockage reaches 2–18 m past
  the stopped car. The only way out is to give the lane back (reverse into the own lane, let it pass).
- Perception reports the stopped car as moving at 1.4–8 m/s in 73/82 stalemate frames, while its
  position stays put (track ids change every frame).

## Why v0002's give_back does not happen on the vehicle

1. `_standoff` requires a *standing* vehicle: perception says it moves → no give_back.
2. With phantom velocity the verifier's NC gate fails every moving plan (the "approaching" car hits
   the moving ego), while a standing plan passes (not at fault).
3. Even with velocities right, TTC fails: the onboard TTC probe shifts the body up to 1 s along its
   motion and gates over the whole plan; slow, long reverses (0.8 m/s, 6–8 s) meet forecast traffic
   and the car behind.
4. Steering back at once swings the body into the cones beside it; the safety check stops the reverse.

## Candidates (`artifacts/runs/standoff/library/`)

| version | change | proxy (perception fix on): wait gives back & verifier passes, stalemate / deep |
|---|---|---|
| v0002 | 12/16 lane_bypass with give_back (baseline candidate) | wait never gives back |
| v0003 | standoff = standing *or oncoming* in that lane within 40 m; those cars stand still while reversing | (lane_bypass only) |
| v0004 | v0003 + `wait` gives the lane back first | 10/30, 11/30 |
| v0005/6 | v0002/v0004 + bridge stationary filter (`scene.json`) | library only, verifier still sees phantoms |
| v0007 | v0004 + reverse clearance 1.3 m, rear gap 1.5 m (TTC probe) | 11/30, 12/30 |
| v0008 | v0007 + reverse at 2 m/s | 10/30, 10/30 |
| v0009 | v0008 + reverse straight until clear of the blockage beside the car | 18/30, 16/30 |
| v0010 | v0009 + wait reverses in 1.5 s slices (judged on the whole way back) | 20/30 (give_back chosen & eligible), 16/30 |

Perception fix: AgenticDriving `RELAY_PERCEPTION_VELOCITY_CHECK=1` (existing, off by default):
a vehicle whose displacement over 1 s says it stands still gets zero velocity; feeds verifier and library.

## CARLA runs

- `custobs_clean`: clean baseline, v0000, A only (bridge fixed; gen_failed = 0).
- `custobs_c10p`: v0010 + `RELAY_PERCEPTION_VELOCITY_CHECK=1`, B only, 4 repeats.

## 12/17 上午：v0011–v0014

代理测试（感知速度修正后；数字 = 能倒回且过验证器的帧 / 帧数，wait 一列）：

| 版本 | 改动 | 僵局 | 深僵局 |
|---|---|---|---|
| v0010 | （基准） | 18/30 | 15/30 |
| v0011 | lane_bypass 每次只倒 2 s | 18/30 | 15/30（lane_bypass 起点帧变差，不采用） |
| v0012 | 已经重叠的物体，远离它的移动不再算碰 | 18/30 | 15/30 |
| v0013 | v0012 + 倒车开头先慢速笔直退出重叠（≤1.2 m/s，≤1 m） | **21/30** | **18/30** |
| v0014 | v0013 + wait 加 yield_m 参数保留"只停"叶子 | 18/30 | 15/30（只停的叶子 TTC 更高，抢走倒回，不采用） |

- v0013 的依据：验证器 `ttc.py _retreat_overlap_exit_mask` 只原谅"慢（≤1.5 m/s）、笔直、1 m 内分开、初始穿透 ≤0.3 m"的倒退。
- 剩下倒不回的帧：在验证器的车框（4.9×2.1 m）里，两车感知框重叠 0.4–1.0 m，超过 0.3 m，任何移动都过不了 NC，库改不了。
- 0027：窄弯道（车道 2.75 m），路障占本车道大半，对面的 Mini 也压进本车道一半，后面有跟车，前后都走不通。
- CARLA：custobs_c10p（v0010，4 次）在跑；之后 conperm / custobs_gen / custobs_c13p 都用 v0013。

## 12/17 中午：感知和 v0015

- 感知两个问题（离线 17 万样本对 GT）：CenterNet 车速封顶约 8.1 m/s；检测网格前方只到 64 m。
  进对向车道那一刻，下一辆对向车在 60–80 m、14 m/s，看不到或被当成 8 m/s。
- AgenticDriving perception_helper 新增两个默认关闭的开关：
  - `RELAY_PERCEPTION_SPEED_FROM_TRACK=1`：报在封顶区间（7.8–8.45）的车，用位移速度；离线 0.5% 估高 >3 m/s。
  - `RELAY_PERCEPTION_RADAR_FAR=1`：前雷达 45–100 m 的运动回波聚类跟踪成 `radar_far` 车。只有单元测试，CARLA 里待验证。
- 0020–0023 对向车流每 ~5.3 s 一辆，lane_bypass 需要 ~9 s 加余量；唯一的路是在本车道里等真空档（偶尔有 13–42 s）。
- harness 按尝试次数给菜单，wait/lane_bypass 常不在菜单里 → v0015：back 的 back_into_lane 换成 v0013 的倒回。
  代理：back_right 僵局 19/30（v0013 11）、深僵局 19/30（9）。
- 评测名字沿用：conperm / custobs_gen / custobs_c13p / custobs_c13r 的 lib_b 都是 **v0015**（名字里的 13 是历史）。
  c13p = v0015 + 速度校验；c13r = v0015 + 速度校验 + 速度修正 + 远距离雷达。

## 12/17 10:30 成功判据有误判 → tools/strict_success.py

- handover_eval 的判据是"没碰撞，并且最后 10 s 内移动 ≥5 m"。顶牛场景里有误判：
  c10p 0020 r1 在最后 10 s 冲进对向车道 9 m，然后和对向车车头对车头停住，却被算成成功。
- 新判据（用真值 repro_log）：交接时前方 0–40 m、横向 3 m 内的道具，最后都要在后保险杠之后，
  并且车回到交接时横向位置 ±1.2 m 内（越过最后一个道具 15 m 以上时不查横向）。
  另外，墙钟超时、只跑到交接后不足 200 步的运行判为无效。
- 全部历史评测重判：约 13 个"成功"翻成失败（基本都是顶牛或正在超车），2 个改判无效，
  0027 有 3 个翻成成功（已越过锥桶区，后来卡在别处）。
- 以后报 CustomObstacles 的结果一律用 strict 判据；progress.sh 已改。

## 12/17 10:55 闭环执行从未打开过

- relay bridge 的 lane_bypass/back_bypass 闭环执行（hold_tick：每个 tick 用实时感知重新评估守卫，
  改动后的计划要再过验证器）要设 `RELAY_CLOSED_LOOP=1` 才启动，默认关闭。
  到今天为止的所有 CARLA 评测，bypass 都是**开环**播放的。
- 现象：0025 c10p 第 400 帧提交的计划是"原地等约 10 s 后起步"，起步时机用第 400 帧的车流算出。
  等待期间后方出现一辆 14 m/s 的车，开环计划照样起步，被 NC 门紧急刹停。
  所有日志统计：lane_bypass 提交 238 次，被 NC 打断 167 次；开环时长 8–12 s 的 80 次里打断了 75 次。
- 停掉 c10p（已跑 9 次，新判据下只有 0027 成功），改跑 custobs_c15cl：
  v0015 + 速度校验 + 速度修正 + 远距离雷达 + `RELAY_CLOSED_LOOP=1`。之后跑 c13r（同样配置但不开闭环）作对照。

## 12/17 11:05 闭环第一次真正跑起来（c15cl）

- 0020 r0：闭环重规划确实在工作（29 个 @closed_loop 事件，hold/make_room/enter/give_way 实时切换，无报错）。
  但 harness 执行中途的 NC 门还是触发了两次：
  1. 第 812 步进入对向车道时：感知准确，拖车侧面只剩 ~0.5 m。NC 门从车的**实际**位置检查剩余计划，
     跟踪误差让这段路径切到拖车的角。闭环只在守卫变化时重规划，长步骤（enter）期间不会修正。
     → bridge 新增 `RELAY_CLOSED_LOOP_REROLL=1`：运动步骤每 0.5 s 从实际位置重跑当前步骤，
     过验证器才采用（Execution.reroll；tests/test_reroll.py）。
  2. 第 869 步倒回时：前方 13 m 对向车真值 0.8 m/s，感知报 7.2 m/s。
     → perception_helper 新增 `RELAY_PERCEPTION_SPEED_DOWN=1`：20 m 内感知速度比位移速度高 3 m/s 以上时
     改用位移速度。离线 55 万个样本：触发 1.26 万次，99.2% 误差变小（5.07→0.28 m/s），0.3% 报低 >3 m/s。
     备份 `artifacts/agenticdriving_backup_1216/perception_helper_before_speeddown_1217.py`。
- 干净基线（v0000，A 组）在每个 episode 有 2–4 次结果后停掉，把 X 线的槽让给 custobs_c15rr
  （v0015 + 四个感知开关 + 闭环 + 重滚）。之后 X 线跑 conperm。

## 12/17 11:30 感知开关在 CARLA 里的验证

- 遥测的 final_agents 只写固定字段，speed_fix/speed_down/radar_far 没有记录（已补，日志改动不影响行为）。
  用真值直接核对 c15cl：快车（真值 >12 m/s）落在封顶区间的比例 14%（干净基线 47%、c10p 39%），
  平均误差 −2.28（干净基线 −3.97）。速度修正有效。
- 远距离雷达（模式 1）在 c15cl 里只检出 2 次：70 m 外一辆车每个 tick 约命中 1 个点，
  感知每 0.25 s 才读一次雷达，"0.6 s 内命中 3 次"几乎达不到。
  新增 `RELAY_PERCEPTION_RADAR_FAR=2`：轨迹保留 1.5 s，没有速度估计时按径向速度沿视线预测，
  已确认的轨迹 0.5 s 内可以外推。合成测试：量程内约 14 次调用确认 11 次（模式 1 只有 1 次）。
  遥测新增 radar_far_debug（每个 tick 的远处运动点数、聚类数、轨迹数），用来核对真实点密度。
- c15cl 0022：37 次 NC 触发，全是倒车类计划（creep_back/back/wait）刚开始就被截停（进度 0、车速 ≈0），
  决策时它们都以 0.583 通过。场景是排队堵死，前车距离约 0.1 m。原因还没确认，需要离线复现验证器。
- c15cl 0023 碰撞：SparseDrive 在第 569 帧进了对向车道，停住后被 15.8 m/s 的对向车撞上。
- c15rr 0021 r0 无效：CARLA 在端口 30500 上超时（干净基线刚停，端口还没释放）。之后要重跑。

## 12/17 11:40 handover 窗口太短；0020/0021/0023 从未真正成功过

- 新判据下，所有评测加起来：0020 0/105、0021 0/100、0023 0/110；0022 只有 1 个运行成功，被复制进了好几个评测目录。
- c15rr 0020 r0 的表现：闭环 lane_bypass 停在本车道里正确等了 30 s，4740–4743 四辆对向车都安全让过。
  等到 hold_max_s 用完交回 SparseDrive，SparseDrive 在前车刚过时开了进去，又和下一辆顶上。
- 车流每 ~7 s 一辆（13.8 m/s，车距 ~97 m），超车需要约 9 s，这辆车要开 123 m：窗口里没有真空档。
  handover 窗口 = 源运行失败后 20 s（交接后最多 60 s），0020 约 34 s，正确的等待在这个窗口里不可能被判成功。
  完整路线没有这么紧的限制。
- 改动：
  - tools/handover_eval.py 新增 `--after-failure` / `--max-window`（默认值不变）。
  - bridge 新增 `RELAY_CLOSED_LOOP_RENEW_S`：闭环等待快到 hold_max_s 时，用实时场景重新开始一次执行，
    不交回 System 0（tests/test_closed_loop_renew.py）。
    没有直接把 hold_max_s 改成 120：unroll 有 80 步 / 40 s 的上限，过长的等待计划会被判 abort。
- custobs_c16w：v0015 + 速度校验 + 速度修正 + 速度下修 + 雷达模式 2 + 闭环 + 重滚 + 续等 120 s，
  窗口约 130 s（--after-failure 2400 --max-window 600）。
- 新增诊断：bridge 在 NC 门截停时把碰撞对象写进 relay_trace（event hold_ended_nc0），用来查 0022 的问题。

## 12/17 12:30 0025：右侧借道失败的原因是幽灵检测，加上同向车道当成对向车道处理

- 0025 的右侧车道和本车同向。路线前方 48 m 停着一辆 SUV（nissan patrol）。
  CenterNet 在它右边 3.5 m（右车道中央）又框出一个车（score 0.76，比真车的 0.65 还高），
  stationary memory 把这个框确认成了静止车辆。clean 和 c15rr 运行里每帧都有，id 一直在变。
- `_pass_offset` 会看前方 look_ahead+10 = 50 m 内所有的静止物体，所以这个幽灵让右车道整段都找不到借道线路，
  闭环 lane_bypass 在 c15rr 里就一直 hold。
- 同向车道原来按对向规则判断：整段要空出 need+margin 秒，乘 1.5 倍速度系数。同向车流跟着本车走，这个条件太苛刻。
- v0017（v0015 + lane_bypass 两处改动）：
  - `line_reach_m=20`：借道线路只看阻塞末端往后 20 m 以内的静止物体。
  - `lane.flow == "same"` 时改用 `_same_way_gap`：区间内没有静止物，旁边没有车，
    后车 3 s 内追不上（v·3+2 m），前车速度 >3 m/s 且领先 5 m 以上。
  - 离线检查 c15rr 0025 r0：能进入借道的帧从 v0015 的 16/77 升到 v0017 的 74/77。
  - 对向车道的 standoff 代理测试（custobs_r2，91 帧）和 v0015 基本一致，只有 1 帧 onset 不同。
- 1025 是同一张地图，源运行撞上的就是这辆 nissan patrol，作为泛化测试。
- custobs_c17：v0017 + 全部配置，0025 ×4、1025 ×4、回归 0024/0026 ×1，在 lane Y 的 c16w 之后跑。

## 12/17 12:45 c15rr/c15cl 里的碰撞都不是库造成的

- 0022 r1（c15rr）：step 535 前车刚过，SparseDrive（System 0，phase=stack）满油门向左打方向开进对向车道，
  开了 4 m、横向 1.1 m 后刹停。半个车身停在对向车道 8 s，之后对向 impala 以 13.8 m/s 过来，
  刹到 0.7 m/s 仍然撞上。
- 之后 creep_back 和 back_right 每次都被 NC 门截停（倒车让道时那辆 impala 在 NC 判定里），只能一直 brake。
- 0022 r0、0023 r1、0021 r2 的碰撞对象也都是对向车：本车停着（v≈0、brake=1），被对向车撞上。
- 这种情况库没有机会介入：SparseDrive 的计划过了验证器（来车在 TTC 视野之外），orchestrator 不会让库接手。
- 能改的只有感知：更早、更准地看到来车，验证器才会拦下 System 0 的进入。不过 95 m 远的车本来就在验证器视野之外。

## 12/17 13:10 c16w 第一轮：3 次碰撞都发生在长窗口的后段

- 0020：闭环 lane_bypass 在本车道等了约 45 s（step 500–1400）。step 1450 开始从静止向左摆出进入，
  实际偏航到 33°（计划是 25°），车头撞上对向车道外侧的路边护栏（static.fence，地图里的物体，场景里没有）。
  - 这段路两条车道各只有 2.75 m 宽。锥桶逼得借道线路贴在对向车道中心（偏移 -0.06），
    计划本身的车身角点就到了 -4.27，路边在 -4.12。
  - 原因：merge 从静止起步时用的是车轮极限曲率（shortest），摆出动作太急。
- 0021：倒车（reverse=1）时撞上 mercedes；0023：路线完成 100%，但倒车打方向时蹭了锥桶。两次都在窗口后段。
- 新的库版本 v0018（v0017 + lane_bypass）：
  - 借道线路在锥桶留出空间时向本车道一侧靠（hug_m=0.8，允许车身伸进本车道 0.8 m）。
  - `_move_out` 逐步拉长摆出动作（entry_s × 1/1.5/2/2.5/3），直到外侧角点离远边至少 0.3 m。
  - 0020 frame 1445：峰值偏航 25.2° → 19.2°，最外角点 -4.27 → -4.10（路边 -4.12）。
  - 代理测试：onset 可用帧 16 → 14，其他不变；0025 进入帧数仍是 75/77。
- custobs_c18（替换掉还没开跑的 c17）：v0018 + 全部配置，0025 和 0020 各 ×4、1025 ×4，
  回归 0024/0026 各 ×1，长窗口；在 c16w 之后跑。
- 0021 c16w：本车用 back_bypass_left 慢速倒车让道时，前方 11 m 原本停着的 mercedes 突然起步（6 m/s），撞上本车车头。
  这是 TM 车辆的行为，库这边没有可改的地方。
- 0023 c16w：back_left 的 reverse_arc 向左倒车时车头往右甩，扫到车头右侧旁边的锥桶。
  v0018 back.py 新增 `_arc_clear`：逐个采样检查整条弧线上车身与静止物的距离 ≥ 0.15 m；
  不满足就把转角乘 0.7，直到满足或转角归零（直线倒车）。
  合成测试：v0015 的车身右角点到 1.5（会撞上），v0018 只到 1.13。
- tests：150 passed。c18 的 lib_b 已更新为包含 back 修复的 v0018。

## 12/17 13:30 长窗口的结论（c16w 第 1–2 轮，按 GT 车流核对）

- 雷达不能再加强：leaderboard 规定最多 4 个雷达（已经全用上），点频固定 1500 pts/s（agent_wrapper.py）；
  这 4 个雷达的数据也会送给 System 0 的 worker。所以既不能加远距雷达，也不能调高点频，除非改评测框架。
  RADAR_FAR=2 在 0020 r1 里只有 12% 的记录给出了远距目标。
- 用 GT 统计对向车过障碍的时间间隔：
  - 0020 r1：整整 149 s 里最长间隔只有 7.9 s，没有一次能超车。库在本车道正确等了 135 s，没有碰撞
    （新判据算失败，但这是做得到的最好结果）。
  - 0020 r0：出现过一次 22 s 的空档，进入时撞上了护栏（v0018 已修）。
  - 0021 r0：经历了三轮。
    1. 进入对向车道后，对向车在 16 m 处停下顶牛。
    2. 让道成功：倒回到横向 -0.5 m，对向车队以 12 m/s 通过（step 1000–1100）。
    3. 之后 12:10:38–12:11:07 这段没有提交任何原语，是 SparseDrive 自己又开进对向车道（step 1100→1200，
       横向 -0.5 → -2.7），前方 22 m 有车在开过来，再次顶牛。最后对向 coupe 撞上了本车。
- 结论：剩下的失败主要发生在库交回控制权之后、SparseDrive 自己开进对向车道的时候。
  库只能在提交的 hold 期间起作用。哪个原语被选中（wait 还是 lane_bypass）由 System 1 决定，
  wait 执行完就会交回控制权。

## 12/17 14:05 ConstructionPermutations 初步结果

- 13:06–13:50 服务器负载 185–209（128 核，主要是其他用户的任务），conperm 头 6 次运行全部崩溃
  （SensorReceivedNoData，或 CARLA 300 s 超时）；同时段 c16w 也崩了 2 次。和槽位、地图都无关，等这一轮跑完统一重跑。
- 0015 B r1 碰撞：hand-over 在 step 644，回放的源运行此时已经向左打进对向车道（step 620–640 steer -0.34）。
  hand-over 后 SparseDrive 加速，2.75 s 后撞上对向 mercedes。按位置变化算，那辆车约 30 m/s（场景设计的快车），
  感知给出 22–23 m/s。A 组（v0000）也同样撞上。从这个 hand-over 点出发几乎躲不开，库没有接手的机会。
- 0019 B 成功 1 次；1015 A、1016 A 各碰撞 1 次（基线）。
- c16w 0020 r2 再次撞上同一处护栏（v0015），坐实了 v0018 要修的这个问题。

## 12/17 14:40 1016 B：顶牛之后所有倒车都被验证器判 NC=0（受冻结的 verifier 限制）

- 1016 B r0：本车斜着（偏航 -18°）伸进对向车道，对向 mercedes 在前方 4 m 处停下顶牛，僵持了 15 s。
  在这期间 System 1 每次只能选 brake，lane_bypass 等原语都不合格。最后 mercedes 慢慢往前蹭，碰到了本车。
- 用 relay 复刻的验证器检查 frame 600：back_bypass、lane_bypass、wait、back 的所有参数组合 nc 都是 0，
  撞上的是 bd_stationary_44（停着的 mercedes），而且在倒车的第 1 个采样点就撞上；原地不动则 nc=1。
- 原因（ttc.py）：
  - 静止车辆的框会被横向加宽 stationary_vehicle_lateral_margin（开车门的余量）。
  - mercedes 斜 22°，加宽后的框和本车框的重叠超过 0.3 m。
  - `_retreat_overlap_exit_mask` 只豁免重叠不超过 0.3 m、1 m 内能脱开、速度 ≤1.5 m/s 的直线后退。
  - 重叠超过 0.3 m 时，任何倒车都会被判碰撞。
  - 这是冻结的验证器的规则，库这边改不了。（另外，库的 _exit_overlap 判定接触只用 0.1 m 的余量，
    比验证器的框小，所以这一步也没有触发。）
- v0019（v0018 + 两处改动，还没测，没排进队列）：
  - lane_bypass / back_bypass 新增 hold→give_back 边：等待时对向车开过来顶牛，可以主动让道。
  - 四个原语的 exit_margin_m 从 0.1 改为 0.6。
  - 对 1016 这种重叠超过 0.3 m 的情况，这两处都没用。

## 12/17 15:05 c16w 跑完（v0015 + 全部配置 + 续等 120 s，长窗口约 130 s）

| ep | ok | fail | collision | invalid |
|---|---|---|---|---|
| 0020 | 0 | 2 | 2（护栏，v0018 修了） | 0 |
| 0021 | 0 | 0 | 3 | 1 |
| 0022 | 0 | 1 | 3 | 0 |
| 0023 | 0 | 2 | 2（其中一次是 back_left 的弧线蹭到锥桶，v0018 修了） | 0 |
| 0025 | 0 | 4 | 0（同向车道 + 幽灵检测，v0017/v0018 修了） | 0 |
| 0027 | 3 | 0 | 0 | 1 |

- 窗口拉长后，这几个场景还是没有一次成功。窗口长了碰撞反而更多，因为碰上 System 0 抢道和 TM 车辆强行通过的机会更多。
- c18（v0018，0025 / 0020 / 1025 + 回归 0024/0026）14:58 开始跑。

## 12/17 16:20 c18 0020 r0 撞车：问题出在 give_back 倒车时的重规划，已修（v0020 + RELAY_SIGNED_SPEED）

- 过程：本车驶入对向车道（l=-2.3）后，对向 mustang 在前方约 10 m 处停下等待。闭环在 give_back 上 34 s 一直在倒车，
  共退了 21 m，速度只有 0.4 m/s，始终没有回到本车道。后来 mustang 往前开，撞上了停在原地的本车。
- 两个原因：
  1. 桥接层拿到的 ego_velo 不带符号：车在倒退，library 却按前进处理。每 0.5 s 重规划一次，give_back 都先
     ro.stop() 刹停再重新起步倒车，所以车一直在爬行。
  2. 每次重规划，give_back 都从头执行"先直线倒退 straight_first_m=2 m"这一段，转向那一步永远轮不到，
     车就一直沿对向车道直线后退。
- 修复：
  - bridge：新增环境变量 RELAY_SIGNED_SPEED，默认关闭。打开后，如果当前计划在这一时刻是倒车，就把场景车速设为负值。
  - v0020（v0019 + give_back 改动，lane_bypass 和 back_bypass 都改）：已经在倒车时不再刹停，也不重做直线段。
- 离线按每 0.5 s 重规划模拟（frame 1300）：
  - v0019 + 无符号车速：12 s 内一直在对向车道（l≈-3.1），速度 0.6 m/s。
  - v0020 + 带符号车速：约 5 s 回到本车道（l=-0.42）。
- tests/test_signed_speed.py 3 个测试通过，全套 153 个通过。
- c18 等 0025 r0 跑完就停掉（v0020 已经包含 v0018 的改动）。接着跑 c19：v0020 + 全部配置 + RELAY_SIGNED_SPEED，
  场景 0020–0023、0025、1025，回归 0024/0026，各 3 次。
- c18 0024 撞车：back_left 让车头斜进左侧车道 25°，原本停着的 dodge 突然以 14 m/s 起步，从左后方撞上。
  0024 在之前所有 eval 里也都是 Failed，不算这次改动造成的退步。

## 12/17 16:10 c18 0025 r0：绕过第一辆违停车后，被右车道的慢速车流卡住

- 第一辆违停车（cooper）已经绕过去了，本车在它前方约 9 m，并回到了本车道。这是之前所有版本都没做到的。
- 前方本车道 7.7 m 处还停着一辆 crown；右车道往前 37 m、47 m 处也各停着一辆车（impala、patrol），车身有一部分压进本车道。
  右车道上的车只以 1.6–2.2 m/s 慢慢挪（mustang、cooper）。
- `_same_way_gap` 规定前车速度低于 lead_min_mps（3.0）就当作"停着、挡路"，所以 gap_open 始终是 False，
  本车一直等到窗口结束。按严格判据，没有锥桶时退回旧规则，结果记为 fail。
- 想解决就要允许"跟在慢车后面并进车道再往前跟车"（pass_ 要能跟车），改动比较大，暂时不做。

## 12/17 16:55 c19 首批结果（v0020 + RELAY_SIGNED_SPEED）

- 0021 r0（还在跑）：闭环 give_back 6 s 退了 7 m，回到距本车道中心 0.4 m 处。说明 CARLA 里爬行问题已经消失。
- 0020 r0：按 route 判定 OK，但严格判据 FAIL：本车只开到 17.4 m、偏左 1.8 m，最后一个锥桶在 21.6 m，没完全过去。
- 0023 r0 撞车：碰撞前 System 1 提交的是 back_right（库的 back），之后是 creep_back，NC gate 在途中刹停。
  对向 mercedes 原本在前方 9 m 处停着等，之后起步撞上本车。路是弯的，我用的路线坐标系在这里不可靠，
  倒车方向还没核实。System 1 的 VLM 每个 episode 只有 15 次查询，用完之后就按默认参数随机挑原语，顶牛阶段比较乱。
- conperm_c20：0019 成功 1，0015 失败 1，1015 失败 1，0016 撞车 1。

## 12/17 17:40 conperm_c20 撞锥桶：是感知漏检加上 _arc_clear 的豁免规则一起造成的（v0021 + RELAY_PERCEPTION_NEAR_PROP_M）

- 0015 B r2、r1 和 1015 B r1 都是撞上锥桶（collisions_layout）。以 r2 为例：back_left 倒车时，车头扫到右侧 1.34 m 处的锥桶 4714。
- 感知侧（perception_telemetry 逐帧查过）：
  - 4714 在 2 m 内一直能检测到，但每次都被 LiDAR/雷达门控当作"未确认的 class-5 框"滤掉（标记 x）。
    车顶 LiDAR 几乎看不到车门旁边的锥桶。
  - 静态记忆的匹配半径是 2 m，相隔 1 m 的锥桶会合并成同一个 track；记忆只保留 2 s。
- 库侧：v0018 的 _arc_clear 会把起点时就在 arc_margin（0.15 m）内的物体整个豁免。4714 离车身只有 0.09 m，
  正好被豁免，所以即使感知看到了也照样会撞。
- 修复：
  - perception_helper 新增 RELAY_PERCEPTION_NEAR_PROP_M（默认 0，即关闭）：
    - 本车 N m 内被门控滤掉、但置信度 ≥0.4 的小锥桶框会保留下来。
    - 这类框也进入静态记忆，匹配半径 0.6 m，保留 15 s（RELAY_PERCEPTION_NEAR_PROP_AGE_S）。
    - 合成测试通过；AgenticDriving 的 83 个感知测试通过。
  - v0021（v0020 + back.py）：起点时离得近但还没接触的物体，弧线上也不能碰到；只有起点已经重叠的物体才豁免。
  - 离线（frame 745，把 GT 锥桶加回场景）：v0020 的 back_left 仍打 22° 转向，会撞；v0021 改成直线倒车。
- 已排队：conperm_c20 跑完后跑 conperm_c21 = v0021 + NEAR_PROP_M=4 + 带符号车速 + 全部配置。

## 12/17 17:55 c19 0022 撞车：creep_back 直线倒车，车头一直留在对向车道 → v0022

- 过程：本车车头斜 18° 伸进对向车道（l=-0.97）。对向 impala 在前方 11 m 处停下，System 1 选了 creep_back，
  直线倒退约 2 m 后车头仍斜在对向车道（l=-0.46）。impala 想从旁边挤过去，蹭到了本车车头。
- v0022（v0021 + creep_back）：当车身斜着伸出本车道（车身角点超出车道边 0.3 m 以上、偏角大于 8°）时，
  creep_back 不再直线倒车，改成按本车道中心线做纯跟踪倒车，把车摆正收回车道；其他情况和原来一样。
- 离线（frame 790）：
  - v0021 倒 3 m 后，车身角点仍在 2.20 m（车道半宽 1.5 m），偏角 -23°。
  - v0022 倒车后角点 1.48 m，偏角 -8°，复刻验证器 0.583，通过。
- tests/test_creep_back_align.py 2 个测试通过。
- 队列：
  - conperm_c21 的 lib_b 在启动前换成了 v0022（同时包含 v0021 的弧线修正），配置 + NEAR_PROP_M=4。
  - custobs_c22：c19 跑完后开始，v0022 + 全部配置 + NEAR_PROP + 带符号车速，场景 0020–0023、1025，回归 0024/0026。

## 12/17 18:40 c19 0020 r2 撞护栏：back_bypass 没有包含 v0018 的窄路修正 → v0023

- 0020 r2 撞的是 static.fence，发生在闭环执行 back_bypass_left 的借道阶段。随后又撞上一辆 cooper。
- v0018 的 hug_m / spill_m / _far_corner 修正只加在 lane_bypass 里，back_bypass 没有。
- v0023（v0022 + back_bypass 改动）：把这三项照搬过去，_move_out 也按车身外角调整驶入时长，和 lane_bypass 一致。
- 离线（c19 0020 r2，左侧借道）：
  - frame 600：车身最外角 -4.23 → -4.06（路边在 -4.12），转向角 25° → 19°。
  - frame 700：-4.32 → -4.17，转向角 21° → 17°。
- custobs_c22 的 lib_b 在启动前换成 v0023。

## 12/17 19:05 conperm_c21 中段（v0022 + NEAR_PROP_M=4）

- 0015：成功 2 次、失败 1 次。这几次交接时前方都没有锥桶，所以严格判据退回旧规则。近处锥桶开关一次都没有触发。
- 0016：3 次全部失败。本车停在 4–7 m 处，往右偏了 1.4–2.5 m，最后一个锥桶在 13.9 m。
  库给出的方案依次是：give_back→hold→make_room；"太近，无法向外摆，后方也没空间"（abort）；
  右侧借道为 back_up→pull_around。车载验证器打分只有 0.17–0.20（阈值 0.43），全部不通过，不是 NC 门拦下的。
  原因还没细查。
- 1016：碰撞 1 次，是之前那类顶牛，验证器的规则让任何倒车都过不了。
- c19（v0020）里 0023 成功 2 次，1025 成功 2 次，都是 SparseDrive 自己绕过去的。

## 12/17 19:15 c19 全部跑完（v0020 + 全部配置 + 带符号车速）——严格判据

| ep | ok | fail | collision | invalid |
|---|---|---|---|---|
| 0020 | 0 | 1 | 2（r1：车头留在对向车道 → v0022 修；r2：撞护栏 → v0023 修） | 0 |
| 0021 | 0 | 1 | 1 | 1 |
| 0022 | 0 | 0 | 3（r0、r1：碰撞发生在 creep_back 期间或刚结束时，车头仍在对向车道 → v0022；r2：刹停时被对向车撞上） | 0 |
| 0023 | 2（都是 SparseDrive 自己绕过去的） | 0 | 1 | 0 |
| 0025 | 0 | 3（右车道车流太慢） | 0 | 0 |
| 1025 | 2 | 0 | 0 | 1 |
| 0024 / 0026 | 各 1 | | | |

- custobs_c22（v0023 + NEAR_PROP_M=4）19:10 开始跑，CARLA 4 个槽位都正常。
- 0016 低分原因（复刻验证器，c21 r2 frame 700）：所有移动方案都是 NC=1，但 soft ttc=0（ep 只有 0.04–0.1），总分 0.18–0.21；
  原地不动是 0.583。本车四周都被占着：左侧（-2.8, 1.6）、右侧（3.9, -0.8）、左前（-1.2, 7.0）各停着一辆车，
  右前（3.1, 3.7）还有一个 2.4×1.8 的静态障碍物。右侧借道的计划最后停在（1.5, 4.0），紧挨着这个障碍物，
  TTC 检查判它 4.2 s 后会碰上。车实际上被夹死了，库这边一时找不到能通过验证器的走法。

## 12/17 19:45 conperm_c21 跑完（v0022 + NEAR_PROP_M=4 + 带符号车速 + 全部配置），按严格判据

| ep | ok | fail | collision | invalid |
|---|---|---|---|---|
| 0015 | 2（都是"前方无锥桶"，按旧判据） | 1 | 0 | 0 |
| 0016 | 0 | 3（被夹死，验证器 soft ttc=0） | 0 | 0 |
| 0019 | 2 | 0 | 0 | 1 |
| 1015 | 0 | 2 | 0 | 1 |
| 1016 | 0 | 1 | 2 | 0 |

- 和 conperm_c20（v0020）比：撞锥桶（collisions_layout）从 3 次降到 0 次。不过这 15 次运行里近处锥桶开关一次都没触发，
  System 1 也没有再选 back_left，所以这个下降不能说明是修复起了作用。
- 车道 X 现在改跑 custobs_c22x：配置和 c22 一样，场景 0020–0023 各 3 次，用来增加 v0023 的样本量。
- c22 0023 r0 撞车：碰撞前 372 步都是 SparseDrive 在开。它往左绕得很远（l=-5.5），再向右切回本车道，
  到 f=22.7 处停下，此时 l=0.41、车身斜 27°。一辆约 25 m/s 的对向 mkz 突然打方向（yaw 129°），撞上本车车头。
  这属于 System 0 交还控制之后的碰撞，不是库的动作造成的。

## 12/17 20:05 c22 0020 r0 碰撞（v0023）：库的执行在车刚拐出去时被验证器打断，车交回 SparseDrive → RELAY_STAND_ON_REJECT

- 经过：lane_bypass_left 执行到第 12.65–30.85 s：先倒车腾空间（实际 0.7 m/s，比计划慢），然后开始向左驶入。
  驶入途中对向来车，guard 切到 give_way，但 give_way 的新方案被验证器否决。enter 步骤没有"always"自环，
  bridge 就把 execute_seconds 置 0，提前结束执行。
  SparseDrive 接手后以 4 m/s 继续往左开，车停在 l=-2.3、车身斜 14°的位置，一半在对向车道。
  后来 back_right 把车倒回到 l=-0.84，但车身仍斜 12°，车头伸出车道 1.1 m。
  此后验证器对所有倒车方案打 0 或 0.167 分（旁边有一辆对向车以 1.5 m/s 慢慢挤过去），
  15 次 VLM 额度用完后又随机试了 70 多轮，全部被否决；step 2012 被对向的 cooper 擦到车头。
- 修复（只改 bridge，默认关闭）：RELAY_STAND_ON_REJECT=1。重新规划被验证器否决、没有自环可退、
  且车身有一角已经越过本车道边线时，不再结束执行，而是原地停住（等同于 brake，不需要验证器通过）；
  每 0.5 s 从车当前位置重新规划被否决的那一步，验证器一通过就继续执行，最多等 6 s 后才结束。
  tests/test_stand_on_reject.py 共 5 项；完整测试 160 项全部通过。
- 安排：c22x 跑完后，车道 X 接着跑 custobs_c23（c22 的配置 + STAND_ON_REJECT），场景 0020–0023 各 3 次。

## 12/17 20:25 v0023 前几次结果，以及 v0024（creep_back）

- c22 r0 的 0020–0023 全部碰撞；c22x 0021 r0 碰撞，0020 r0 失败。
  - c22 0021 r0：本车正在 brake，被 impala 撞上。
  - c22 0022 r0：creep 前进约 0.8 m/s 后停下，车身斜 10°、横向 l=-0.37。
    对向 audi 以 13.8 m/s 驶来，擦到本车车头（车道宽 3.0 m，车头外角伸到边线附近）。
  - c22x 0021 r0：SparseDrive 撞了锥桶（System 0）。
  - c22x 0020 r0：lane_bypass_left 不停续期 hold，一直到窗口结束都没过去。
- 根因（creep_back）：
  - _gap_behind 用的是 scene.free_distance。它只排除整个落在参考点前方的物体，所以一辆对向车经过车头旁边时，
    free distance 算成 0，触发 obstacle_near 打断，back_to_lane 1.5 s 就停了（离线 c22 0022 f1200：斜 -11°，外角超出边线 0.5 m）。
  - pure pursuit 预瞄 5 m，转向只有约 6°，摆正太慢；停止条件放到"外角超出边线 0.3 m、斜度 8°"就算完成，太宽松。
- v0024 = v0023 + creep_back 的三处改动：
  - _gap_behind 只统计越过后保险杠的物体；
  - lookahead 改为 3.0 m；
  - 新增 done_margin_m=0、done_skew_deg=4，倒车要倒到车身完全回到车道内、斜度 ≤ 4° 才停（上限仍是 distance + 3 m）。
  - 离线对比（v0023 → v0024）：
    - c22 0022 f1200：外角 2.01 → 1.35（车道半宽 1.50），斜度 -11° → -5°；
    - c19 0022 f790：1.50 → 1.24，-8° → -5°；
    - c22 0020 f1450：1.55 → 1.23（半宽 1.38），-8° → -4°。
  - 复刻验证器：对向车正从旁边经过时（f1200、f1450），两版都是 NC=0；其余帧两版都是 0.583。
    所以 v0024 只在车过去之后、而且按 v0023 会停得太早的情况下才有提升。
  - 测试：tests/test_creep_back_v0024.py 2 项。
- custobs_c23 的 lib_b 改为 v0024（后又改为 v0025）：c22 的配置 + RELAY_STAND_ON_REJECT。

## 12/17 20:32 c22x 0020 r0：车开进对向车道后两车顶牛，give_back 只倒了 1 m → v0025

- 经过：本车开进对向车道（l=-2.04，车道宽 2.75 m）停住。前方 9.8 m 有一辆对向车停着等我们让路。
  本车道里还有锥桶一直排到车头前方，库的计划只剩 START→hold（blocked）这一步，每轮续期，一直等到窗口结束。
- in_their_way 不成立：give_back 的 probe 只能倒 1 m，gained=0.06 < 0.3。原因有两层：
  1. _body_hits 对所有方向都用 1.3 m 余量，而车右后方 0.39 m 处正好是原来绕过的那个施工箱（斜放，2.4×1.5）。
     1.3 m 本来只是为了覆盖验证器 TTC 沿运动方向把车身前移最多 1 s，侧向用不着这么大。
  2. 判断"什么时候可以往回切"的 span 只从车尾往后 2 m 开始找障碍，漏掉了车后方的施工箱，
     结果车倒 3 m 就开始往右切，正好切向施工箱。
- v0025 = v0024 + lane_bypass / back_bypass 的两处改动：
  - _touching / _body_hits 拆分前后和侧向余量：前后仍为 yield_clearance_m=1.3，侧向为 yield_side_clearance_m=0.3；
  - 新增 _span_behind：把本车道里与 span 后端相距不到 merge_gap_m 的静止物体合并进来，
    使车先直线倒过施工箱再切回本车道。
  - 离线（c22x 0020 r0，f1400 / f1600）：v0024 只给出 hold；v0025 给出 give_back→stop_back→hold→make_room，
    共倒约 21 m（用时 11 s），车回到本车道；复刻验证器在 f1400、1600、2000 三帧都打 0.583（通过）。
  - tests/test_give_back_v0025.py 共 2 项；完整测试 164 项全部通过。
- custobs_c23 的 lib_b 改为 v0025：c22 的配置 + RELAY_STAND_ON_REJECT。
- 20:40 停掉 c22x（v0023 的已知问题在 v0025 里已修，再跑价值不大），已完成的 3 次结果保留；车道 X 立即开始跑 c23（v0025 + STAND_ON_REJECT）。
- c22 1025 r0（v0023）：失败，ego 停在 18.8 m 处、横向 -0.7 m。lane_bypass_right 被提交了 5 次，
  每次执行 0–0.4 s 就被 NC 门打断、紧急刹车（右车道是同向车流，车速 11–16 m/s）。
  - 复刻验证器 f1785：plan 为 hold→enter→pass→return，NC=0，碰撞对象是对向的 bd_7，发生在第 15 个采样点（约 7.5 s，正在切回本车道时）。
  - 道路在左弯，这段方案一直沿车道中心线走（横向偏移 0）。bd_7 按匀速外推这时早已开到车后 44 m，
    所以复刻的 NC 应该是用了日志里 bd_7 的真实未来轨迹；车上的验证器用的是感知预测，两者不同。
    原因还没查清，暂时搁置。
- c22 0020 r1（v0023）碰撞：和 c22 0020 r0 是同一种情况。back_right 被 NC 门中途打断，车停在 l=-1.04、车身斜 -11°（车头伸进对向车道）。
  对向的 audi tt 慢慢挤过来，停在车头左前 4 m 处，step 1784 低速蹭上。这正是 v0024 的 creep_back 倒回车道
  要处理的姿态（在对向车经过前或经过后执行），c23 会验证。
- c22 0021 r1：失败，ego 停在 8.0 m 处、横向 -4.3 m（在对向车道里），属于 v0025 give_back 要处理的那类情况。
- c23 0023 r0（v0025）：碰撞对象是锥桶 4714（step 1090）。碰撞前 418 步都是 SparseDrive 在开（System 0）：库最后只执行了一串 brake，交回控制后 SparseDrive 右转撞上锥桶，与库的动作无关。c22 0023 r1 则按严格判据成功。
- c23 0021 r0（v0025）：碰撞对象是锥桶 4714。碰撞前 356 步都是 SparseDrive 在开（System 0）：
  库最后那次 back_right 执行到 8 s 被 NC 门打断，之后只有 wait / brake，再往后交回 SparseDrive。
- c23 0020 r0（v0025）：失败，ego 回到 -5.6 m 处、横向 -0.1 m。lane_bypass_left 的执行一直持续到窗口结束（2727 tick）。
  这期间反复出现 hold→enter(gap_open)→give_way(gap lost) 的循环，但车始终没开出本车道。
  - 对向车道是 CARLA TM 的连续车流，约每 13 s 一辆，车速约 13 m/s。repro 日志里的速度字段记为 0.2，不能用；
    看新生成的 actor id（4744、4752、4754……）可以确认车流存在。感知测到的车速 12.8–13.8 m/s，是对的。
  - 借道区间 s_lo=27.5 到 s_hi=86.8，长约 59 m（锥桶、警示牌、碎石连成一整段），need_s=10.65 s。
    gap_open 的条件是对向车在 10.65 + 2.5 s 内到不了 86.8 m。按 1.5 倍车速算，对向车要在约 290 m 以外，
    按原速算也要约 225 m 以外；而车流间距只有约 170 m。所以只有在看不到车的时候才会判断有空当，
    车一开始驶入，下一辆车出现在约 85 m 处，就判断空当没了、让行退回。
  - 结论：这不是库的 bug，而是车流太密，按冻结的验证器（它用感知预测的对向车轨迹）也不可能通过；
    就算把驶入过程压到最快（约 7–8 s），所需间距也有约 220 m，仍大于 170 m。暂不处理。
- c23 0020 r1：和 r0 一样，车一直在本车道里等，没开出去（hold 210 次、make_room 67 次、enter 18 次、give_way 10 次）。
  对照 c22（v0023）的 0020：3 次全是碰撞。v0025 把碰撞变成了"在本车道里安全等到超时"。
  - 绕行时间拆分（f1500）：
    - move_out 用时 6.2 s（窄路，entry_s 按车身外角被拉长到 3 倍，速度 2.5 m/s），车头到 46.6 m；
    - 越过障碍用时到 8.7 s（车头 63.8 m，速度 11.3 m/s）；
    - 车身回到本车道用时到 10.15 s（车头 80.7 m）。
  - 按对向车 13 m/s 匀速、余量 2.5 s 计算，起步时对向车至少要在约 245 m 以外（乘 1.5 倍系数则要约 330 m）。
    就算把 move_out 的速度提一倍、省下 3 s，也还要约 206 m，仍大于车流间距约 170 m。结论仍然是：车流太密，在冻结的验证器下无解。
- c23 0022 r0（v0025）碰撞：
  - SparseDrive 先把车头开出到 l=-1.32、斜 -15°。之后 System 1 连续 15 次选 brake，把 VLM 额度用完了，库的原语一次都没被选中。
  - 额度用完后随机选到 back_right，把车从 l=-0.95 倒回到 -0.32。执行到 2.25 s 被 NC 门打断，因为对向 cooper 从 11 m 处开始起步。
  - 车停住时斜 -10°，车头外角超出车道边线约 0.26 m（车道宽 3.0 m）。cooper 从 l=-2.5 处挤过去，step 1188 蹭到车头。
  - 这一次主要是 System 1 的选择问题，库能改的余地很小。v0024 的 creep_back 能倒到完全回到车道内，但前提是 System 1 选它。
- c23 0021 r1（v0025）：失败，ego 停在 4.2 m 处、横向 -1.2 m。
  - lane_bypass_left 在 enter 阶段被 harness 的 NC 门打断（是 harness 打断的，不是 bridge 否决，所以 STAND 没有触发）。
  - 之后 System 1 连选 13 次以上 brake，把额度用完，车一直半截停在外面。
- 小结（CustomObstacles 0020/0021）：对向是连续车流，绕过施工区约需 10 s，需要对向车道空出约 220–250 m，
  而感知范围只有约 85 m。所以 enter 只能在"看不见车"的时候开始，开出去后下一辆车进入感知范围，
  车上验证器的 NC 门就会打断，车被困在外面。验证器和 System 1 都是冻结的，库能做的是：不进去（v0025 在 c23 0020 上已经做到，安全超时），
  或者进去之后让行（give_back / stand）。要真正通过，需要更远的感知距离（radar 受 leaderboard 上限限制），或者更稀疏的车流。

## 12/17 22:05 0025：back_bypass 漏移植的两处 → v0026

- c19 0025 的 3 次里，System 1 多数选的是 back_bypass_right，而它的计划一直只有 hold。原因有两个：
  1. v0023 移植窄路修正时漏掉了 line_reach_m 上限。右车道 40–50 m 外停着的车也被算进 pass line 的约束，结果 _pass_line=None。
  2. back_bypass 没有 _same_way_gap：同向车道里只要有行驶的车，就被当成"占用"。
- 逐帧扫描（c19 0025 r2，lane_bypass，每 100 帧一次）：700、1800、2000、2600 帧都判为 OPEN。
  其余帧被挡住的原因是后车不到 3 s 车距，或旁边有车。所以车流里确实有空当。
- v0026 = v0025 + back_bypass 的两处改动：
  - 加上 line_reach_m=20 的上限；
  - 同向车道走 _same_way_gap，参数 follow_horizon_s、follow_margin_m、lead_min_mps、lead_gap_m 与 lane_bypass 相同。
  - 离线：f900/1800/2600 三帧 v0025 都没有 line，v0026 有；gap_open 在 1800、2000、2600 帧为 True。
  - 复刻验证器：
    - f1800：back_bypass 从 v0025 的 hold（0.583）变成 make_room→hold→enter→pass（0.51）；
    - f2000：变成 hold→enter→pass→return（0.549）；
    - f2600：从 v0025 的 0.345（不通过）变成 0.549。
  - tests/test_back_bypass_v0026.py 共 2 项；完整测试 166 项全部通过。
- 安排：
  - conperm_c25 21:59 启动，22:01 才把 lib_b 换成 v0026，所以第一批（0015/0016/0019 r0）可能加载的还是 v0025；
  - 车道 X 在 c23 之后跑 custobs_c26：v0026 + 全部配置 + STAND，场景 0025 共 4 次，加上 1025 和回归 0024/0026。
- c23 0020 r2（v0025）碰撞：
  - step 1500 时 lane_bypass_left 判断有空当开始驶入，那时 cooper 还在前方约 124 m，超出感知范围。
  - step 1650 本车已到 l=-2.0、斜 -18°，cooper 进到 37 m 内，NC 门打断，车倒回一部分。
  - 车停在 l=-0.78、斜 -18°，车头外角超出边线约 1.2 m（车道宽 2.75 m）。cooper 停在 4.1 m 外，step 1902 相蹭。
  - 这和 0020/0021 小结里说的是同一个限制：感知范围约 85 m，而安全驶入需要约 220 m。
- 想过一个办法：在感知范围边缘假设一辆"看不见的对向车"，再判断空当。但只要借道区间的远端超过约 70 m，或者需要的时间大于（70 − s_hi）/13 s，
  就永远不会驶入，等于在双向道路上完全禁用 lane_bypass。它只是把碰撞换成超时，不能提高成功率，所以不采用。
- c23 0022 r1：失败，车停在 12.8 m 处、横向 -1.5 m（最后一个道具在 37.4 m）。back_bypass_left 执行了 119 tick，
  最后提交的是 lane_bypass_left，没有 NC 打断，到窗口结束还没过去。
- conperm_c25 第一批（可能是 v0025）：0015 ok（前方已无道具，按旧判据），0019 ok（跑完全程），1015 ok（ego 开到 78 m，已越过最后一个道具 17.7 m；前面库执行了 lane_bypass_left ×2 和 back_left，最后 102 步是 SparseDrive 开完），0016 fail（又是被夹死）。1015 在 conperm / c20 / c21 里此前从没成功过。
- conperm_c25 0015 r1 碰撞两次，都是 System 0：(1) 交接后 3 s（step 702）SparseDrive 以 4.4 m/s 撞上 mercedes 4747；(2) step 1118 左右，back_left 被 NC 打断后，SparseDrive 往前开约 7 m，右侧擦到锥桶 4714（间距 0.01 m）。

## 12/17 22:45 c23 跑完（v0025 + STAND_ON_REJECT），按严格判据：12 次里成功 1 次

| ep | ok | fail | collision |
|---|---|---|---|
| 0020 | 0 | 2（车流太密，在本车道里安全超时） | 1（驶入时对向车还在感知范围外） |
| 0021 | 0 | 1 | 2 |
| 0022 | 0 | 1 | 2 |
| 0023 | 1（SparseDrive 开完） | 0 | 2 |

- 碰撞发生时谁在控制：
  - 0021 r0、0023 r0：SparseDrive 撞锥桶；
  - 0022 r0：System 1 一直选 brake，车头斜在外面时被蹭；
  - 0021 r2、0022 r2、0023 r2：碰撞时 ego 都在执行 brake（车停着、车头斜在外面，被对向车撞上）；
  - 0020 r2：驶入时对向车在感知范围外。
- STAND_ON_REJECT 在 12 次里一次都没触发：bridge 的重新规划被否决、且车已出车道的情况没有出现，打断都来自 harness 的 NC 门。
- 结论：CustomObstacles 0020–0023 的瓶颈不在库的几何计算。
  - 两车顶牛时，车头斜着停在对向车道里；对向车流里的车会挤过去，或者停下来相蹭。
  - 车上验证器的 NC 门会打断所有倒车（车框与对向车预测轨迹一开始就重叠）。
  - 感知范围约 85 m，远小于驶入所需的约 220 m。
  - System 1 的选择和 SparseDrive 接手后的驾驶，库都管不了。
  继续在这 4 个场景上调库，收益很低。下一步看 0025（v0026）和 ConstructionPermutations。
- 22:42 车道 Y 在 conperm_c25 之后排队 other_c27：v0026 + 全部配置 + STAND，场景是从没用库跑过的 E_0 失败 BadParking 0005/1008、PedestrianCrowd 0065/0069、FullyBlocked 1032、CustomObstacles 1022，各跑 2 次。
- 23:05 conperm_c25 1015 r1 碰撞：ego 停着刹车（brake ×17），对向 charger 4747 从 l=2.7 拐进本车道（step 875 时 l=0、882 时 l=-0.7），迎面撞上静止的 ego。是 NPC 绕过施工区时压过来的，ego 没有动作。0015 r2 的成功是靠旧判据（前方已无道具）。c26 回归：0024、0026 都 ok。
- 23:20 conperm_c25 1016 r1 碰撞：step 440–500 对向 mercedes 5233 开过来，停在 ego 车头前（中心距 4.6 m，几乎贴上），之后一直不动。step 840 ego 开始执行 back_left 时记了一次碰撞。根源是 NPC 冲到静止的 ego 面前，不是库造成的。r0 的碰撞发生在 back_bypass_left→brake 期间，原因未细查。c26：0025 r1 因 CARLA 启动超时判无效（基础设施问题）；1025 r0 ok，靠 SparseDrive 开完，库的 lane_bypass_right 被 NC 打断 2 次。
- 23:25 c26 0025 r0 ok（跑完全程）：System 1 一次也没选 back_bypass（lane_bypass_right ×5，每次都被 NC/拒绝打断）。144.8 s 后由 SparseDrive 接手开完，不能算 v0026 的功劳。conperm_c25 1015 r2 撞了 layout。
- 23:37 c26 1025 r1 撞购物车 4708：step 2579 起 SparseDrive 接手，左转加速到 9.7 m/s，直冲路左边的购物车。step 2633 System 1 选了 swerve_right（车速 7.7 m/s，购物车在前方 9.7 m、l=-1.7），1 s 后被 harness 的 NC 门打断、紧急刹车，step 2646 侧面擦到购物车。责任主要在 SparseDrive。conperm_c25 1015 r2 撞锥桶：碰撞时是 SparseDrive 在开（33.75–37.25 s）。
