# Relay 工作规矩

本文件写给在 Relay 上工作的 Claude 会话。项目本身是什么见 `README.md`。

## 固定不动的部分

- System 0/1/2（SparseDrive、VLM 选择、验证器、执行监控）不改。Relay 只改原语库 `library/`。
- AgenticDriving（`/data/jiageng/AgenticDriving-main`）自带的 primitive 代码已在 12/15 原地删除：
  - 删掉的内容：lane_bypass 的锁定、空档门、高精地图借道和倒回、道路封闭等待、执行时的借道豁免，以及高精地图换道。
  - 装上库以后，每个恢复候选都经 `materialize_recovery_primitive` 由 `relay/library/bridge.py` 回答。
  - 改前的文件备份在 `artifacts/agenticdriving_backup_1215/`。
  - 不要往 AgenticDriving 里加回任何 primitive 逻辑。
- 不提交 git，除非用户明确要求。

## 一轮修复的顺序（每一步过了检查点才进下一步）

1. **基线**：用 `tools/handover_eval.py` 在 CARLA 上跑当前库，只跑 A 组。
   - 检查点：没出结果（`no result`）的运行要剔除后补跑，直到所有运行都有效。
2. **按场景类别聚类**，选一个类别来修。
3. **按失败类型拆分**：碰撞 / 卡住 / 出界。
   - 检查点：确认下一步的案例来源能覆盖**占多数的失败类型**。
   - 反例（12/15）：卡住 55 次、碰撞 37 次，但修复只看碰撞，结果只改到了 brake。
4. **定位失败片段**，这是最难的一步，必须先做完：
   - 碰撞：取碰撞时刻正在执行、或刚执行完 1 秒内的动作（`implicated`）。这只说明出事时车在做什么，要再看前面的决策。
   - 卡住：用 `tools/locate_stuck.py` 按 CARLA 真实记录（`repro_log.jsonl`）逐帧找。一帧要同时满足以下条件才算失败片段：
     - 车停着；
     - 路线车道前方有障碍；
     - 左侧有车道，且接下来几秒有空档；
     - 车仍然没出去。
   - **不要**凭经验取时刻（例如"第一个、中间、最后一个恢复"）。12/15 这样取的 69 个时刻里，有 42 个库的回答是"前面没东西可绕"。
   - 检查点：抽查一部分定位出的帧，看当时的场景和库给的理由，确认它们确实对应失败原因，再进第 5 步。
5. **代理仿真确认 + 修复**：`tools/evolve.py --cases handover-located:<name>@<regex> --targets implicated --target-regex <Base 路线>`。
   - 每次尝试的顺序：先改结构，再做参数范围演化，然后配对验证，最后看安装条件和预测是否应验。
   - `must_progress` 的案例（卡住）里，中止、不适用、验证器拒绝都算失败，没有"让出"的分数。
   - 交给 System 2 的证据里，要写明失败类型和定位依据。
6. **CARLA A/B**：`handover_eval.py --a <旧库> --b <新库>`，结果分三组看：
   - 目标组（Base）；
   - 泛化组（Generalization，修复时完全不用）；
   - 回归组（其他类别里原本成功、并且用到被改 primitive 的路线，每条 2 次）。
   - 同一个 `--name` 下，已完成的运行按（路线, A/B, 第几次）跳过，不看用的是哪个库。换了 B 库就要换名字，或者先把旧的 B 行移出 `results.jsonl`。

## CARLA 运行

- 接管评测一律用 `tools/handover_eval.py`：
  - 用旧的世界设置（old world）回放旧控制，在失败的那次恢复之前 40 步接管；
  - 成功的条件：无碰撞，并且窗口结束时没有卡住。
- 并发 6–8 个槽。12 个槽约 25% 的运行会因 CARLA 超时（300 s）没出结果，24 个槽会让整台机器过载。
- 估显存：每个槽约 6 GB。先用 `nvidia-smi` 看剩余显存，不碰其他用户的进程。
- 停止运行时，只按本次运行目录里的 `eval.pgids`、`vlm.pgids`、`carla.pgids` 结束进程组，不要用 `pgrep -f` 去匹配宽泛的字符串。

## 汇报

- 用户要求用中文、结论先行、只给关键数字和待决事项。
- 每个任务开始前先给预计时间。
- 跑长任务时每 10 分钟汇报一次进度。
