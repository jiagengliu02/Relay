# 12/16–12/17 所有修改汇总

全部没有 git commit。System 0/1/2 和验证器没改。AgenticDriving 只改了 `perception_helper.py`，新增的都是默认关闭的环境变量开关，备份在 `artifacts/agenticdriving_backup_1216/`。

## 1. 库版本（`artifacts/runs/standoff/library/`，每个版本是上一个的完整拷贝加改动）

| 版本 | 原语 | 改动 | 起因 |
|---|---|---|---|
| v0002 | lane_bypass | 加 give_back（顶牛时让道），12/16 的基础候选 | 31/39 失败是顶牛 |
| v0003 | lane_bypass | 前方 40 m 内同车道有停着或迎面来的车就算顶牛；倒车期间把这些车当静止 | 感知把停着的来车报成在开 |
| v0004 | wait | 先把车道让出来 | |
| v0005/6 | — | v0002/v0004 + bridge 静止过滤（实验用，不采用） | |
| v0007 | 倒车类 | 倒车与周围净距 1.3 m、后方 1.5 m（对齐车载 TTC 探针） | |
| v0008 | 倒车类 | 倒车速度 2 m/s | |
| v0009 | 倒车类 | 先直线倒，直到离开旁边的阻挡再打方向 | 倒车时打方向扫到锥桶 |
| v0010 | wait | 每段只倒 1.5 s，整段一起判定 | |
| v0011 | lane_bypass | 每次只倒 2 s（不采用） | |
| v0012 | 全部 | 已经重叠的物体，往远离它的方向移动不算碰 | |
| v0013 | 倒车类 | 先慢速直线退出重叠（≤1.2 m/s、≤1 m），对齐验证器的豁免规则 | 代理 18→21/30 |
| v0014 | wait | 保留"只停"的选项（不采用） | |
| v0015 | back | back_into_lane 改用 v0013 的倒回 | System 1 的菜单里常常没有 wait/lane_bypass |
| （v0016） | — | 跳过，没有这个版本 | |
| v0017 | lane_bypass | `line_reach_m=20`（太远的静止物不再约束借道线路）；同向车道改用 `_same_way_gap` | 0025：幽灵检测加上同向车道当对向处理 |
| v0018 | lane_bypass、back | 窄路时借道线路向本车道靠（hug/spill），拉长驶入动作让车身外角留在路内；back 加 `_arc_clear`（整条弧线检查车身与静止物的距离） | 0020 撞护栏；0023 倒车扫到锥桶 |
| v0019 | lane/back_bypass | hold→give_back 边；exit_margin 0.1→0.6 | 1016 顶牛 |
| v0020 | lane/back_bypass | give_back 已经在倒车时不再刹停，也不重做直线段 | c18 0020：give_back 一直爬行 |
| v0021 | back | 起点时离得近但还没接触的物体，不再整个豁免 | conperm 撞锥桶 |
| v0022 | creep_back | 车身斜着伸出时，按车道中心线跟踪倒车，把车摆正 | c19 0022 车头留在对向车道 |
| v0023 | back_bypass | 移植 v0018 的窄路修正 | c19 0020 r2 撞护栏 |
| v0024 | creep_back | 前视距离 5→3 m；"已回到车道"的判据更严；只把真正挡在车后的物体算作后方阻挡 | c22 0022 车头还在外面就停了 |
| v0025 | lane/back_bypass | give_back 侧向净距单独设为 0.3 m；`_span_behind`（阻挡区段向后延伸到身后的静止物） | c22x 0020 只倒了 1 m |
| v0026 | back_bypass | 补上 `line_reach_m` 上限和 `_same_way_gap`（v0023 移植时漏了） | 0025 里 back_bypass 一直只 hold |

## 2. Relay bridge / 执行层（`relay/library/bridge.py`、`execute.py`），新增的都是默认关闭的开关

- 修复 candidate-stack ERROR（之前恢复动作在起步时就报错）
- `RELAY_CLOSED_LOOP=1`：闭环执行 lane/back_bypass，每个 tick 用实时感知重新评估守卫，改动后的计划要再过验证器。在此之前所有 CARLA 评测都是开环
- `RELAY_CLOSED_LOOP_REROLL=1`：运动步骤每 0.5 s 从实际位置重新规划当前步骤，过验证器才采用
- `RELAY_CLOSED_LOOP_RENEW_S`：等待快到 hold_max_s 时，用实时场景重新开始一次执行，不交回 SparseDrive
- `RELAY_SIGNED_SPEED=1`：倒车时场景车速取负值
- `RELAY_STAND_ON_REJECT=1`：重新规划被否决、车又在车道外时，原地停住，最多 6 s，期间继续尝试重新规划
- 诊断：NC 门截停时把碰撞对象写进 relay_trace（hold_ended_nc0）；`store.py` 小改

## 3. 感知（AgenticDriving `perception_helper.py`，默认关闭的开关）

- `RELAY_PERCEPTION_VELOCITY_CHECK`（原来就有）：位移显示静止的车，速度置 0
- `RELAY_PERCEPTION_SPEED_FROM_TRACK=1`：报在封顶区间（约 8 m/s）的车，改用位移速度
- `RELAY_PERCEPTION_SPEED_DOWN=1`：20 m 内感知速度比位移速度高 3 m/s 以上时，改用位移速度
- `RELAY_PERCEPTION_RADAR_FAR=1/2`：前雷达 45–100 m 的运动回波跟踪成车辆（模式 2：轨迹保留更久，可以外推）
- `RELAY_PERCEPTION_NEAR_PROP_M` / `_AGE_S`：本车 N m 内被门控滤掉的小锥桶框保留下来，并进入静态记忆
- 遥测补记 speed_fix、speed_down、radar_far_debug（只是日志）

## 4. 工具

- `tools/locate_stuck.py`、`locate_collisions.py`、`locate_standoff.py`：失败定位（同时看真值和系统输入，标出责任方）
- `tools/strict_success.py`：严格判据（越过道具并回到车道；墙钟超时判无效）
- `tools/handover_eval.py`：新增 `--after-failure` / `--max-window`（长窗口）
- `tools/proxy_standoff.py`、`proxy_compare.py`：离线代理加复刻验证器做对比
- `tools/build_review.py`：评测审阅网页
- `relay/sim/runner.py`、`proxy_env.py`：代理场景的车道匹配；停着但伸出车道被撞，算本车的错

## 5. 测试（新增 13 个文件，全套 166 个通过）

test_closed_loop_yield、test_merged_bypass、test_bridge（更新）、test_standoff_wait、test_reroll、test_closed_loop_renew、test_signed_speed、test_creep_back_align、test_stand_on_reject、test_creep_back_v0024、test_give_back_v0025、test_back_bypass_v0026

## 6. CARLA 评测（严格判据）的主要结论

- CustomObstacles 0020–0023：c23（v0025）12 次里成功 1 次。瓶颈在冻结部分：
  - 感知约 85 m，而安全借道需要约 220 m；
  - 车头斜着伸出车道后，验证器的 NC 门否决所有倒车；
  - 多数碰撞是车停着时被对向车撞上，或者 SparseDrive 撞的。
- ConstructionPermutations（conperm_c25，v0025/v0026）：
  - 0019 成功 3/3，0015 成功 2/3，1015 成功 1/3（之前从没成功过）；
  - 0016 失败 3/3（四周被堵死）；
  - 1016 碰撞 2/2（NPC 撞向静止的本车）。
- 0025 / 1025（custobs_c26，v0026）正在跑；回归场景 0024、0026 都通过。
- 已排队 other_c27：BadParking 0005/1008、PedestrianCrowd 0065/0069、FullyBlocked 1032、CustomObstacles 1022。
