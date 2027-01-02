# Truck Dynamic MINCO

面向单铰接重型半挂车的动力学约束轨迹规划开发方案。

## 1. 项目定位

本分支在现有 Tracailer 仓库内开展 Truck Dynamic MINCO 方向的设计与后续实现，不新建独立仓库，不修改 main。

目标平台为一辆牵引车连接一辆半挂车：**一个第五轮铰接点、一个铰接角**。不开发多节挂车链式模型。当前工程目标以约 49 t 组合车辆为对象，牵引车头和挂车长度参考值分别约为 7.5 m、13 m；这些是项目背景描述，不是完整车辆几何参数，不能直接代替轴距、质心、第五轮和轴组位置。

目标工况：
- 城市道路主干道及变道；
- 城市路口转弯；
- 连续弯道和 S 弯；
- 目标运行速度范围 60–80 km/h。此范围是道路运行目标，不意味着路口转弯必须保持该速度；规划器必须根据曲率、轮胎力、载荷、道路附着和制动能力主动降速。

核心路线：

1. 建立可信的单铰接半挂车平面动力学模型。
2. 复用 Tracailer 的 MINCO 参数化和必要的几何规划思想。
3. 先实现 Kinematic MINCO + Dynamic Feasibility。
4. 再实现动力学约束直接进入优化器的 Joint Dynamic MINCO。
5. 最后接入 Gaea RT，并通过独立仿真、SIL、影子模式验证。

**MINCO 是轨迹参数化与优化工具，不等同于微分平坦性。** 高速情况下不再依赖“路径切线方向等于车身航向”或“曲率直接决定实际转向角”的无侧偏假设。动力学方程、执行器和轮胎约束必须显式参与验证或优化。

## 2. 文档索引

| 文档 | 内容 |
|---|---|
| [00_PROJECT_CHARTER.md](00_PROJECT_CHARTER.md) | 目标、范围、设计决策和非目标 |
| [01_VEHICLE_MODEL_SPEC.md](01_VEHICLE_MODEL_SPEC.md) | 单铰接 4-DOF 平面模型、轮胎、第五轮、执行器和侧倾扩展 |
| [02_DYNAMIC_MINCO_OPTIMIZATION.md](02_DYNAMIC_MINCO_OPTIMIZATION.md) | MINCO 参数化、Stage A、Joint Dynamic MINCO、配点和求解策略 |
| [03_SOFTWARE_ARCHITECTURE.md](03_SOFTWARE_ARCHITECTURE.md) | 模块边界、C++ 接口、数据契约和 Gaea 适配 |
| [04_VALIDATION_PROTOCOL.md](04_VALIDATION_PROTOCOL.md) | 模型验证、场景矩阵、指标和准出门禁 |
| [05_TRACAILER_MIGRATION_AUDIT.md](05_TRACAILER_MIGRATION_AUDIT.md) | 上游代码复用、改造和不直接复用项 |
| [06_PARAMETER_IDENTIFICATION.md](06_PARAMETER_IDENTIFICATION.md) | 车辆参数清单、辨识数据和配置治理 |
| [07_IMPLEMENTATION_ROADMAP.md](07_IMPLEMENTATION_ROADMAP.md) | P0–P3 工作包、依赖关系和交付清单 |

## 3. 阶段定义

- **P0 — Vehicle Dynamics Foundation**：车辆几何、质量惯量、第五轮约束、轮胎和转向执行器模型；完成数值验证与实车数据辨识。
- **P1 — MINCO + Dynamic Feasibility**：保留上游 MINCO 几何轨迹生成，增加速度规划、动态仿真、全车碰撞和硬约束验证。
- **P2 — Joint Dynamic MINCO**：将单铰接动力学和执行器方程直接加入稀疏 NLP，联合优化轨迹、时间和控制输入。
- **P3 — Gaea Integration**：封装独立 C++17 核心，接入现有规划接口，完成 SIL、闭环回放和实车影子验证。

## 4. 当前基线与状态

- Repository: Claude-Samson/Tracailer
- Development branch: feat/truck-dynamic-minco
- Base branch: main
- Base commit: cf4d8e6becd56402481cf20018972d60088d4d28
- 本轮提交范围：仅增加本目录设计文档；不修改原始算法、参数、ROS 节点或构建系统。
- 本目录是设计基线，不代表 P0 模型已经实现，也不代表任何车辆安全性能已经验证。

## 5. 核心设计决策

1. 固定为一个牵引车 + 一个半挂车 + 一个第五轮铰接点。
2. 采用 4 个广义坐标描述平面刚体组合系统；完整状态还包括广义速度和执行器状态。
3. 牵引车和挂车航向角均作为独立动态变量；不得将航向强制等同于路径切线方向。
4. 以第五轮几何约束消元挂车位置，轮胎力通过接触点 Jacobian 映射到广义力。
5. P0 先采用可辨识的线性侧偏模型；P1/P2 再引入带摩擦饱和的非线性轮胎模型。
6. 第一阶段不宣称完整抗侧翻验证；侧倾自由度和悬架模型作为后续扩展。
7. P1 的动态可行性检查是独立硬门禁；优化器不能自行证明其结果安全。
8. 所有物理阈值必须来自 OEM 数据、实车辨识、法规/企业安全要求或经批准的保守边界，不得在文档或代码中臆造。
9. 在线实时性必须通过目标硬件上的 P95/P99/最坏情况测量确认，不预先承诺 IPOPT 或任一求解器满足车端周期。
10. Gaea/ROS 仅作为适配层；车辆模型、MINCO 和验证器保持无 ROS 核心。

## 6. 立即执行顺序

先完成 P0 的车辆参数契约和方程推导，再实现独立参考模型及 C++ 模型；在模型验证通过前，不启动大规模 Dynamic MINCO 优化器开发。