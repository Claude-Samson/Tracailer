# Tracailer Migration Audit

## 1. 审查范围

审查基于当前 main 分支代码结构和本轮已读取文件，目的是确定迁移边界，不构成逐行安全审查或数学正确性证明。

上游：
- Repository: Claude-Samson/Tracailer
- Base commit: cf4d8e6becd56402481cf20018972d60088d4d28
- License: BSD 3-Clause，修改/再分发时保留版权、许可和免责声明；不得未经许可使用原作者/贡献者名称背书。

主要文件：
- README.md
- src/planner/include/planner/trailer.hpp
- src/planner/include/planner/arc_opt.h
- src/planner/src/arc_opt.cpp
- src/planner/include/planner/hybrid_astar.h
- src/planner/src/hybrid_astar.cpp
- src/planner/include/planner/grid_map.h
- src/planner/src/grid_map.cpp
- src/planner/include/planner/mpc.h
- src/planner/src/mpc.cpp
- src/planner/src/planner.cpp
- src/planner/params/*.yaml
- src/planner/include/utils/minco.hpp

## 2. 可复用部分

### 2.1 MINCO 数学实现

优先研究并复用：
- utils/minco.hpp；
- utils/banded_system.hpp；
- 多段多项式系数求解和导数计算；
- 已有轨迹分段、持续时间和系数表达。

复用前必须增加独立单元测试，确认多项式边界条件、连续性、导数和数值条件。保留 BSD-3-Clause 许可声明。

### 2.2 几何规划思路

可参考：
- Hybrid A* 作为几何初值；
- ESDF/SDF 查询；
- MINCO 连续轨迹优化；
- 牵引车/挂车状态可视化。

但这些组件需要以目标车辆几何和动力学重新校验，不可直接用小型机器人参数替换。

### 2.3 可复用工具代码

Eigen 线性代数、带状矩阵、基础轨迹分析等可在确认依赖和许可后复用。ROS 可视化代码可以留在 adapter/demo 层，不进入核心动力学库。

## 3. 必须重构的部分

### 3.1 Trailer 类和状态维度

README 说明通过 TRAILER_NUM 编译宏改变挂车数量。当前项目只需要一个挂车，迁移后应将核心模型固定为单铰接构型，避免把多节挂车泛化逻辑带入动力学核心。

trailer.hpp 中已有 length、Ltail、Lhead 等几何字段和车体可视化逻辑，可作为参数语义参考。但必须重新定义：
- 牵引车质心；
- 牵引车后轴/驱动轴组；
- 第五轮位置；
- 挂车质心；
- 挂车轴组；
- 车体前后悬和完整多边形。

当前参考点与新模型参考点不一定相同。参数迁移必须经过坐标转换和实车测量。

### 3.2 第五轮偏置的一致性

源码包含 Ltail/Lhead 参数和多处状态传播/几何计算，但不能据此假定所有规划、优化和控制方程都以相同方式处理第五轮偏置。

已检查的 arc_opt.cpp 动力学约束片段使用 vtrailer*sin(theta_diff) 与 Lhead*dtheta 构造挂车运动学残差；该残差表达没有显式呈现牵引车 Ltail 项。必须结合其参考点定义重新推导，不能仅通过修改 YAML 的 Ltail 值宣称模型正确。

迁移门禁：
1. 统一参考点定义；
2. 从第五轮约束重新推导单挂车运动学；
3. 推导接触点 Jacobian；
4. 对状态传播、优化约束、MPC 模型和可视化分别做一致性测试；
5. 与实车数据对照。

### 3.3 Hybrid A* 前端

planner.cpp 的 plan() 当前调用 hybrid_astar.pureAstarPlan(start,end)，随后调用 arc_opt.optimizeTraj(front_path, ...)。当前流程中挂车姿态会在路径处理/重建阶段恢复，不能将前端搜索结果视为完整的动态可行半挂车路径。

迁移策略：
- 保留快速几何初值生成能力；
- 初值后执行完整单挂车状态传播；
- 对牵引车和挂车完整 footprint 做碰撞验证；
- 不允许用铰接角裁剪制造虚假可行状态；
- 如需要完整 trailer-aware search，作为后续独立工作包，不阻塞 P0/P1。

### 3.4 ArcOpt 目标和约束

arc_opt.cpp 同时包含 MINCO 轨迹生成、挂车运动学等式、速度/加速度/曲率约束和 ESDF 代价。它是面向原始运动学规划问题定制的优化器，不应整体复制后继续叠加重卡动态约束。

策略：
- 复用 MINCO 参数化与必要系数求解；
- 将车辆模型从 ArcOpt 中解耦；
- 重写约束计算层；
- 先做 Stage A 动态验证；
- Stage B 用独立稀疏 NLP 组织动力学等式和控制变量。

### 3.5 碰撞检查

当前优化片段使用若干代表点查询 ESDF，不能直接视为对真实牵引车/挂车完整车身的连续碰撞证明。

此外，grid_map.h 的 getDisWithGradI 在地图外返回距离 0 和零梯度。对新规划器而言，地图外/未知区域必须由明确的保守边界策略处理，不能依赖零梯度让优化器自行恢复。

迁移策略：
- 使用真实车体多边形或经过验证的保守包络；
- 对牵引车和挂车分别计算姿态；
- 优化中使用平滑距离近似；
- 输出前使用独立多边形/扫掠碰撞检查；
- 地图外和未知区域按不可行或明确降级处理。

### 3.6 MPC 控制器

当前 controller.yaml 示例参数包含 dt=0.1 s、predict_steps=10、max_speed=2.0 m/s；mpc.cpp 使用低维状态和速度/转向输入进行跟踪。该控制器不能直接代表 60–80 km/h 半挂车的动态控制器，也没有完整轮胎力、横摆惯性和执行器动力学约束。

结论：
- 保留为上游低速仿真/基线参考；
- 不直接作为目标车辆的动态可行性证明；
- P1 使用目标平台实际控制器或经过验证的动态跟踪控制器；
- P3 再评估与现有 MPC/OT-MPC 的接口和性能。

## 4. 不应直接迁移的工程部分

- ROS1 节点与话题耦合；
- 小型机器人尺寸和参数 YAML；
- 原始 simulator 的车辆质量/惯量假设；
- 原始 MPC 的状态、输入和速度边界；
- 原始终端区域与简化碰撞包络；
- 原始手写梯度约束整体。

这些内容可用于复现论文基线，但不能作为 49t 半挂车的工程模型。

## 5. 迁移映射表

| 上游组件 | 处理方式 | 目标 |
|---|---|---|
| minco.hpp | 优先复用并测试 | 多段轨迹参数化 |
| banded_system.hpp | 评估复用 | MINCO 线性系统 |
| trailer.hpp | 几何语义参考，核心重写 | 单铰接车辆几何 |
| arc_opt.cpp | 拆分，重写约束 | Dynamic MINCO/独立 NLP |
| hybrid_astar.cpp | 保留为初值候选 | 目标车辆几何搜索 |
| grid_map.cpp/h | 适配 | ESDF 与地图边界 |
| mpc.cpp/h | 仅作低速基线 | 目标动态控制另行验证 |
| simulator.cpp | 不作为物理真值 | 建立独立车辆模型仿真器 |
| ROS messages | adapter 层重建 | Gaea/规划接口 |

## 6. 迁移实施顺序

1. 固定上游 main 基线，不在 main 上改动。
2. 对 MINCO 核心建立回归测试。
3. 新建无 ROS 的 vehicle_model core。
4. 固定单铰接几何和第五轮参数契约。
5. 实现 P0 动力学模型与参考仿真。
6. 将 MINCO 作为 Stage A 初值生成器。
7. 实现全车碰撞和 Dynamic Feasibility。
8. 独立实现 Stage B Joint Dynamic MINCO。
9. 最后接入 Gaea。

## 7. 许可证与来源

Tracailer 仓库 LICENSE 为 BSD 3-Clause。复用/修改代码时：
- 保留原版权声明、许可条件和免责声明；
- 在 NOTICE 或文件头记录来源和修改；
- 不使用原作者/贡献者名称暗示背书；
- 新增代码单独标注作者和许可证策略；
- 对第三方依赖逐项确认许可证兼容性。

本审查只给出迁移设计结论；进入代码实现前仍需固定具体源文件版本并进行差异级审查。