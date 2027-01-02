# WP0.5 参数辨识与 G0 验证证据报告（Synthetic Noisy Benchmark (8 Trips, 6 Maneuvers)）

- **当前门禁裁决**：`PROVISIONAL（仅完成合成真值闭环验证，尚未导入实车数据，不可签发实车 G0 PASS）`
- **轮胎模型**：`fiala`
- **允许用于规划硬约束**：`False`
- **参数文件**：`truck_dynamic_minco/build/identified_synthetic_provisional.yaml`（运行 `run_synthetic_g0_benchmark.py` 自动生成）

## 1. 参数辨识结果与 95% 置信区间

| 参数 | 辨识值 | 标准差 (SE) | 95% 置信区间 | 单位 |
| :--- | ---: | ---: | :--- | :--- |
| `steering_time_constant_s` | 0.1550 | 0.0006 | [0.1539, 0.1562] | s |
| `tractor_front_c_alpha` | 267977.4705 | 223.0455 | [267540.3014, 268414.6396] | N/rad |
| `tractor_drive_c_alpha` | 414948.7722 | 249.3107 | [414460.1232, 415437.4212] | N/rad |
| `trailer_axle_c_alpha` | 789064.6506 | 942.4652 | [787217.4187, 790911.8824] | N/rad |
| `tractor_yaw_inertia_kgm2` | 42578.4256 | 84.7044 | [42412.4051, 42744.4462] | kg*m^2 |
| `trailer_yaw_inertia_kgm2` | 355625.6698 | 759.2183 | [354137.6018, 357113.7377] | kg*m^2 |

## 2. 独立验证集（完整行程切分）重放误差对比：辨识前 vs 辨识后

| 通道 | 辨识前 RMSE | 辨识后 RMSE | 误差降幅 |
| :--- | ---: | ---: | ---: |
| `r1_radps` | 0.12678 | 0.00154 | 82.37x |
| `r2_radps` | 0.09909 | 0.00148 | 66.82x |
| `beta_rad` | 0.09402 | 0.00188 | 49.88x |
| `vy1_mps` | 1.16690 | 0.01959 | 59.55x |
| `delta_actual_rad` | 0.00117 | 0.00079 | 1.49x |
| `pos_err_m` | 4.18772 | 0.02840 | 147.47x |

## 3. 各验证行程峰值误差与发生时刻

| 行程 ID | 工况 | r1 峰值误差 (时刻) | beta 峰值误差 (时刻) | 位置峰值误差 (时刻) | 最大摩擦利用率 | 最大 \|LTR\| |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| `val_steady_circle_60kph` | `steady_circle` | 0.0051 rad/s @ 2.02s | 0.0069 rad @ 2.12s | 0.063 m @ 4.14s | 0.806 | 1.066 |
| `val_lane_change_75kph` | `lane_change` | 0.0044 rad/s @ 4.88s | 0.0060 rad @ 2.10s | 0.068 m @ 3.40s | 0.430 | 0.519 |
| `val_slalom_70kph` | `slalom_s_curve` | 0.0050 rad/s @ 0.92s | 0.0053 rad @ 4.28s | 0.066 m @ 4.56s | 0.488 | 0.524 |
| `val_straight_cruise_80kph` | `straight_cruise` | 0.0040 rad/s @ 3.54s | 0.0066 rad @ 1.84s | 0.071 m @ 1.98s | 0.012 | 0.000 |

## 4. 工况覆盖与未验证范围声明

- **已覆盖工况**：lane_change, slalom_s_curve, steady_circle, step_steer, straight_accel_brake, straight_cruise
- **缺失工况**：无
- **明确未验证范围**：尚未覆盖真实 49 t 实车称重/轴荷、空载与多载荷分布、低附着冰雪实车测试及真实挂车航向传感器延迟/噪声特性；相关参数当前严格标注为 `provisional`。
