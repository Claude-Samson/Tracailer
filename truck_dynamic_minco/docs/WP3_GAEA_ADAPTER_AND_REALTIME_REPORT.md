# P3 工程化集成（Gaea Adapter）、实时耗时基线与实车影子回放报告

## 0. 架构边界与治理声明

- **严格解耦（ADR / 03_SOFTWARE_ARCHITECTURE）**：核心库 `truck_dynamic_minco_core` 与共享库 `libtruck_dynamic_minco_capi.so`、`truck_dynamic_minco_gaea_adapter` 均 **零 ROS/Gaea 运行时二进制依赖**（经 `ldd` 门禁验证）。`GaeaTruckPlannerAdapter` 仅负责 DTO 转换、杆臂/单位/零偏映射、版本与时间戳质量门禁、预算管理及安全降级裁决，不重复实现第五轮运动学或轮胎动力学。
- **线程安全与无状态**：`GaeaTruckPlannerAdapter` 持有不可变 `std::shared_ptr<const VehicleParameters>` 快照，无跨调用可变状态，已在 4 线程并发测试中验证零数据竞争与确定性输出；超时或失败时强制清空轨迹并返回 `publish_approved=false`，绝不发布历史未验证轨迹。
- **治理声明**：当前 `robotruck_hr_empty_trailer_identified.yaml` 仍为 `status: provisional`，在生产模式下默认强制返回 `UNCERTAIN` + `publish_approved=false`；下方基准与影子回放均在显式 `shadow_mode_only=true` 下运行，用于工程化与实时性验证，**不构成实车量产发布授权**。

## 1. WP3.1 & WP3.3：输入契约与故障注入门禁矩阵（Catch2 `test_gaea_adapter_p3` 100% 实测通过）

| 故障/异常注入场景 | 期望裁决 | 错误码 | 降级动作 | `publish_approved` | 输出轨迹 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 影子模式 + provisional 显式开启 | `PASS` | `OK` | `REJECT_OUTPUT`（影子抑制） | `false` | 非空（仅审计） |
| 生产模式 + provisional 参数 | `UNCERTAIN` | `INVALID_VEHICLE_PARAMETER` | `CONTROLLED_DECELERATION` | `false` | **清空** |
| 生产模式 + `verified` 参数快照 | `PASS` | `OK` | `NONE` | `true` | 非空（独立复核通过） |
| 挂车铰接角缺失/无效 (`valid_for_control=false`) | `UNCERTAIN` | `INVALID_INPUT_STATE` | `CONTROLLED_DECELERATION` | `false` | **清空** |
| 定位/底盘/铰接角时间戳过期 (`age > 0.20 s`) | `FAIL` | `STALE_STATE` | `CONTROLLED_DECELERATION` | `false` | **清空** |
| 坐标系不匹配 (`NED != ENU`) | `FAIL` | `INVALID_INPUT_STATE` | `HOLD_SAFE_STOP` | `false` | **清空** |
| 车辆参数集版本不匹配 | `FAIL` | `INVALID_VEHICLE_PARAMETER` | `REJECT_OUTPUT` | `false` | **清空** |
| 路面附着置信度过低 (`0.10 < 0.30`) | `UNCERTAIN` | `INVALID_INPUT_STATE` | `CONTROLLED_DECELERATION` | `false` | **清空** |
| 计算预算耗尽 (`compute_budget_ms=0.001`) | `FAIL` | `SOLVER_TIMEOUT` | `CONTROLLED_DECELERATION` | `false` | **清空** |
| 路径存在硬障碍物碰撞 | `FAIL` | `TRACTOR/TRAILER/SWEEP_COLLISION` | `HOLD_SAFE_STOP` | `false` | **清空** |
| 4 线程并发共享同一不可变 Adapter 实例 | `40/40 PASS` | `OK` | — | — | 结果位级一致 (`<1e-12`) |

## 2. WP3.2：C++17 Release 实时耗时基线（`benchmark_stage_a_realtime`，每场景 `200` 次热态统计）

| 场景 | 迭代次数 | 裁决 | 回退次数 | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `E1_46t_70kph_lane_change` | 200 | PASS (shadow) | 1 | 9.478 | 9.522 | 9.823 | 10.135 |
| `E3_46t_60kph_s_curve` | 200 | PASS (shadow) | 2 | 44.246 | 44.954 | 45.843 | 48.432 |
| `E6_46t_65kph_obstacle_bypass` | 200 | PASS (shadow) | 3 | 39.219 | 39.598 | 40.790 | 42.405 |
| `R1_robotruck_25kph_lane_shift` | 200 | PASS (shadow) | 1 | 15.594 | 15.686 | 15.731 | 16.110 |
| `R2_robotruck_32kph_s_bend` | 200 | PASS (shadow) | 1 | 25.221 | 25.624 | 25.804 | 26.812 |
| `R3_robotruck_28kph_obstacle_bypass` | 200 | PASS (shadow) | 1 | 20.076 | 20.237 | 20.282 | 20.643 |

## 3. WP3.3：HR `truck_20261214` 实车日志影子模式 SIL 批量回放

- **回放配置**：从 `truck_20261214_kpi_cache.npz` 中 6 条实车运动切片抽取共 **`48`** 个有效带挂实车规划帧（真实 `ego` 参考路径 + 真实 `road_bounds` 廊道 + `robotruck_hr_empty_trailer_identified.yaml`），经 C-ABI 调用真实 C++17 `StageAPlanner` + 2.5 ms RK4 独立验证器。
- **总体统计**：`PASS (shadow) = 46/48`、`FAIL = 2`、`UNCERTAIN = 0`；C-ABI 端到端耗时 **P50 = `8.43 ms`、P95 = `12.32 ms`、P99 = `23.71 ms`、Max = `32.31 ms`**（10 Hz / 100 ms 周期余量充足）。

| 实车切片 ID | 影子帧数 | PASS (shadow) | FAIL | UNCERTAIN | P50 (ms) | P95 (ms) | 峰值摩擦利用率 | 峰值 \|LTR\| |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `20261214114100` | 6 | 5 | 1 | 0 | 8.84 | 9.08 | 0.473 | 0.017 |
| `20261214112600` | 5 | 4 | 1 | 0 | 11.40 | 28.32 | 0.614 | 0.364 |
| `20261214112500` | 10 | 10 | 0 | 0 | 9.26 | 13.20 | 0.480 | 0.260 |
| `20261214112800` | 10 | 10 | 0 | 0 | 8.19 | 8.62 | 0.474 | 0.032 |
| `20261214112700` | 9 | 9 | 0 | 0 | 8.07 | 8.35 | 0.474 | 0.015 |
| `20261214113900` | 8 | 8 | 0 | 0 | 8.39 | 8.72 | 0.474 | 0.016 |

## 4. CI 一键验收门禁与 G3 退出条件状态

- 已提供可复现一键验收脚本：`truck_dynamic_minco/scripts/verify_truck_dynamic_minco.sh`（覆盖 Release 编译零告警、8/8 CTest、C++17 实时基准、28/28 pytest 及零 ROS 依赖门禁）。
- **G3 工程能力已就绪项**：接口契约与故障注入、实时预算与耗时（远低于 10 Hz / 100 ms 周期）、多线程安全、独立验证硬门禁、实车日志影子回放均已实测通过。
- **G3 实车量产放行前置剩余项**：与 G0/G1/G2 相同，需补齐空/满载地磅分轴称重与目标最高车速段实车路采，完成参数 `verified` 升级及独立安全审查后方可开启 `publish_approved=true`。
