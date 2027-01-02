# Software Architecture and Interface Specification

## 1. 架构原则

- 核心库使用 C++17。
- 数学模型、MINCO、优化器和验证器不依赖 ROS。
- ROS/Gaea 仅通过 adapter 层接入。
- 动力学仿真器、优化器和独立验证器有清晰边界。
- 所有状态、几何和参数使用 SI 单位及明确坐标系。
- 运行时不允许缺失关键车辆参数时静默使用默认值。
- 所有输出都携带车辆参数版本、模型版本和验证状态。

## 2. 推荐模块结构

~~~text
truck_dynamic_minco/
  include/truck_dynamic_minco/
    common/
    vehicle_model/
    hitch/
    tire/
    actuator/
    minco/
    speed_optimizer/
    dynamic_optimizer/
    collision/
    feasibility/
    interfaces/
  src/
    vehicle_model/
    hitch/
    tire/
    actuator/
    minco/
    speed_optimizer/
    dynamic_optimizer/
    collision/
    feasibility/
    adapters/
  config/
  tests/
  benchmarks/
  docs/
~~~

职责：

| 模块 | 职责 |
|---|---|
| common | 单位、时间、状态、错误码和数值工具 |
| vehicle_model | 4-DOF 单铰接动力学、质量矩阵和广义力 |
| hitch | 第五轮几何、Jacobian、铰接状态 |
| tire | 线性/非线性轮胎及联合滑移约束 |
| actuator | 转向、驱动和制动执行器 |
| minco | 多段多项式参数化与导数计算 |
| speed_optimizer | 弧长域速度曲线优化 |
| dynamic_optimizer | Joint Dynamic MINCO 和配点 NLP |
| collision | 牵引车/挂车多边形、SDF 和扫掠检查 |
| feasibility | 动态约束检查、失败分类和余量报告 |
| adapters | Gaea/ROS 消息转换，不承载物理模型 |

## 3. 核心 C++ 数据契约

以下是逻辑接口建议，实际字段可随实现调整，但语义和单位必须保持稳定。

~~~cpp
struct VehicleGeometry {
    double tractor_cg_to_hitch_m;
    double trailer_cg_to_hitch_m;
    double tractor_wheelbase_m;
    double tractor_front_axle_x_m;
    double tractor_drive_axle_x_m;
    double trailer_axle_group_x_m;
    double tractor_width_m;
    double tractor_front_overhang_m;
    double tractor_rear_overhang_m;
    double trailer_length_m;
    double trailer_width_m;
};

struct VehicleMassProperties {
    double tractor_mass_kg;
    double trailer_mass_kg;
    double tractor_yaw_inertia_kgm2;
    double trailer_yaw_inertia_kgm2;
    double tractor_cg_height_m;
    double trailer_cg_height_m;
};

struct ArticulatedTruckState {
    double x_tractor_cg_m;
    double y_tractor_cg_m;
    double yaw_tractor_rad;
    double yaw_trailer_rad;

    double xdot_tractor_world_mps;
    double ydot_tractor_world_mps;
    double yaw_rate_tractor_radps;
    double yaw_rate_trailer_radps;

    double steering_actual_rad;
    double articulation_angle_rad;
    double timestamp_sec;
};

struct DynamicTrajectoryPoint {
    double time_from_start_sec;
    double x_tractor_cg_m;
    double y_tractor_cg_m;
    double yaw_tractor_rad;
    double x_trailer_cg_m;
    double y_trailer_cg_m;
    double yaw_trailer_rad;

    double vx_tractor_mps;
    double vy_tractor_mps;
    double yaw_rate_tractor_radps;
    double yaw_rate_trailer_radps;

    double ax_longitudinal_mps2;
    double ay_lateral_mps2;
    double steering_command_rad;
    double steering_actual_rad;
    double steering_rate_radps;

    double articulation_angle_rad;
    double articulation_rate_radps;
};

struct DynamicFeasibilityReport {
    bool feasible;
    std::string failure_code;
    std::vector<std::string> violated_constraints;

    double max_tire_friction_utilization;
    double max_abs_articulation_rad;
    double max_abs_articulation_rate_radps;
    double max_abs_lateral_accel_mps2;
    double max_abs_yaw_rate_radps;
    double max_abs_steering_rate_radps;
    double min_normal_load_n;
    double min_obstacle_clearance_m;
    double max_load_transfer_ratio;

    std::string vehicle_parameter_version;
    std::string model_version;
    std::string validator_version;
};
~~~

接口必须进一步明确：
- tractor/trailer 质心与车体参考点的区别；
- 世界系速度和车体系速度的区别；
- beta 的符号约定；
- 转向角是方向盘角还是前轮等效转角；
- Fx 是总力、轴组力还是轮端力；
- 载荷转移指标的正负方向；
- 不可用数据如何表达（显式 validity/quality，不用 0 代替缺失）。

## 4. 输入契约

规划输入至少包括：
1. 当前车辆状态及时间戳；
2. 挂车航向或铰接角测量/估计及质量标志；
3. 道路参考线、道路边界和可行驶走廊；
4. 障碍物几何及其时间相关占用；
5. 速度上限、行为意图和终端约束；
6. 车辆几何/动力学参数版本；
7. 路面附着估计及其置信度；
8. 规划时限和计算预算。

缺少挂车航向/铰接状态、车辆参数版本不匹配、状态过期或坐标系不一致时，必须返回输入无效或降级结果。

## 5. 输出契约

输出包含：
- 时间参数化的牵引车和挂车状态；
- 速度、加速度、横摆和转向参考；
- 铰接角及其变化率；
- 全车碰撞余量；
- 轮胎/执行器/稳定性约束余量；
- PASS/FAIL/UNCERTAIN 状态；
- 失败原因和建议降级动作；
- 参数、模型和验证器版本。

只有 PASS 可进入正常规划输出；UNCERTAIN 不能伪装成 PASS。若上游接口暂不支持 UNCERTAIN，adapter 必须映射到明确的保守失败/降级策略。

## 6. 错误码建议

- INVALID_INPUT_STATE
- STALE_STATE
- INVALID_VEHICLE_PARAMETER
- HITCH_GEOMETRY_INCONSISTENT
- INITIAL_STATE_IN_COLLISION
- NO_GEOMETRIC_PATH
- NO_DYNAMIC_FEASIBLE_SPEED_PROFILE
- NLP_INFEASIBLE
- SOLVER_TIMEOUT
- DYNAMICS_RESIDUAL_TOO_LARGE
- TIRE_FORCE_LIMIT
- STEERING_LIMIT
- ARTICULATION_LIMIT
- ROAD_BOUNDARY_VIOLATION
- TRACTOR_COLLISION
- TRAILER_COLLISION
- SWEEP_COLLISION
- INDEPENDENT_VALIDATION_FAILED

错误码需保持稳定并在测试中覆盖。

## 7. 依赖与构建

- Eigen：向量、矩阵和线性代数；
- CasADi：离线符号建模、自动微分和 NLP 原型；
- IPOPT：离线 NLP 求解；
- C++17：核心实现；
- Python：参考模型、数据分析和测试编排；
- ROS/Gaea：只在 adapter 层依赖。

上游 Tracailer 当前是 ROS1/catkin 工程，README 以 ROS Noetic/Ubuntu 20.04 为示例，并依赖 CasADi 等组件。迁移时应先建立独立 core target，再逐步适配现有构建，避免把 ROS1 依赖扩散到模型层。

## 8. 实时性与线程安全

- 不在模型层执行 ROS callback、文件 I/O 或可视化。
- 优化器实例不共享可变内部状态。
- 车辆参数在一次规划调用期间不可变。
- 所有循环和迭代均有显式预算。
- 超时必须返回 SOLVER_TIMEOUT，不得返回上一次未验证轨迹。
- 输出轨迹在发布前必须通过独立验证器。
- 记录求解耗时、迭代数、约束残差和回退原因。

## 9. Gaea 适配

适配层负责：
- Gaea 车辆状态到 ArticulatedTruckState 的转换；
- 参考路径/走廊/障碍物转换；
- 车辆参数版本加载；
- 规划请求与超时管理；
- 轨迹和验证报告转换；
- FAIL/UNCERTAIN 的安全回退。

不得在 adapter 中重新实现第五轮运动学或轮胎动力学。