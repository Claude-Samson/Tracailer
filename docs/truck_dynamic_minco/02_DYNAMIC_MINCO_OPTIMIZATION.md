# Dynamic MINCO Optimization Specification

## 1. 核心原则

MINCO 是连续轨迹参数化与导数能量优化方法，不是车辆动力学模型，也不意味着重型半挂车在高速工况下仍满足简单的运动学微分平坦映射。

本项目采用两阶段路线：

- Stage A：Kinematic MINCO + Speed Profile + Dynamic Feasibility。
- Stage B：Joint Dynamic MINCO，将车辆动力学等式、执行器和轮胎约束直接纳入稀疏 NLP。

Stage A 是 Stage B 的初值生成器和独立基线，不是可跳过的临时工作。

## 2. 坐标变量与状态

使用 01_VEHICLE_MODEL_SPEC.md 中的广义坐标：

q(t) = [X1(t), Y1(t), psi1(t), psi2(t)]^T

挂车质心位置由第五轮几何约束计算。牵引车/挂车速度和轮胎接触点速度由 qdot 与 Jacobian 得到。

动力学方程：

M(q) qddot + h(q,qdot) = Q(q,qdot,delta,Fx)

转向执行器状态：

tau_delta * delta_dot = delta_cmd - delta

控制变量第一版：
- delta_cmd：前轮转角命令；
- Fx：等效纵向驱动力/制动力，需按轴组分配规则映射。

若模型引入独立驱动/制动执行器状态，则将其状态方程和约束加入同一优化问题。

**禁止强制使用** psi1 = atan2(Y1dot, X1dot) 或 delta = atan(L*kappa) 作为高速动态模型的精确关系。它们可用于低速初值或参考量，不能代替动力学约束。

## 3. Stage A — Kinematic MINCO + Dynamic Feasibility

### 3.1 几何初值

复用 Tracailer 的必要搜索和 MINCO 轨迹表示，得到牵引车几何参考路径以及单挂车初始姿态传播。上游路径只作为初值；必须用目标车辆几何重新生成车身包络和挂车轨迹。

### 3.2 速度规划

将路径按弧长 s 参数化，优化 v(s) 或 w(s)=v(s)^2。使用 w 可以将纵向加速度关系写为：

ax = v * dv/ds = 0.5 * dw/ds

初始速度规划应同时考虑：
- 道路限速和目标速度；
- 曲率引起的横向需求；
- 纵向加速/制动能力；
- 纵向 jerk；
- 轮胎纵横向摩擦耦合；
- 挂车动态响应；
- 弯道制动和安全停车距离；
- 障碍物、路口和行为规划给出的速度约束。

v^2*|kappa| 可用于初筛，不得作为最终动态可行性证明。速度上界必须由动态模型、轮胎力和车辆参数共同决定。

### 3.3 动态仿真

将路径和时间参数化参考交给实际候选跟踪控制器与执行器模型，使用 01 文档的动力学模型闭环仿真。记录：
- 参考路径与实际牵引车/挂车轨迹；
- 实际转向角和转向速率；
- 轮胎侧偏角及纵横向力；
- 铰接角及变化率；
- 横摆角速度、横向加速度；
- 法向载荷和摩擦利用率；
- 全车碰撞和道路边界余量。

动态验证应区分：
1. 轨迹在动力学方程下是否存在可行控制；
2. 指定控制器能否跟踪该轨迹；
3. 独立验证器是否确认所有硬约束满足。

三者不能混为一谈。

### 3.4 失败处理

优先级：
1. 在不改变路径的前提下降低局部速度；
2. 重算加速度/jerk 连续的速度曲线；
3. 若仍不满足动态约束，修改几何路径；
4. 若无可行解，拒绝轨迹并返回明确失败原因。

不得通过放宽安全约束、裁剪铰接角或忽略轮胎饱和来强行输出轨迹。

## 4. Stage B — Joint Dynamic MINCO

### 4.1 MINCO 参数化

将 q(t) 的四个分量分别表示为分段五次多项式：

q_i(t) = sum_{j=0}^{5} c_ij * tau^j

其中 tau 是该段局部时间。每段系数由端点/中间点约束和 MINCO 映射产生。必须明确每段持续时间、节点状态、边界条件和连续性阶次。

最低要求：
- q、qdot、qddot 在段间连续；
- 对高动态工况评估是否需要更高阶连续性；
- 通过解析导数计算 qdot/qddot；
- 避免直接把离散位置点作为唯一优化变量。

MINCO 的最小导数能量结构可保留，但加入非线性动力学等式后，不能假设原始解析消元仍然给出完整最优解。

### 4.2 优化变量

建议采用：
- MINCO 轨迹节点/系数的独立参数；
- 每段持续时间 T_i；
- collocation 节点上的 delta_cmd；
- collocation 节点上的 Fx；
- 转向实际状态 delta（作为状态轨迹或配点变量）。

q(t) 的导数由多项式解析得到。转向执行器方程必须在配点处满足。控制采用分段常值、线性或低阶多项式插值，并在验证中检查段间变化。

### 4.3 动力学等式约束

在每个 collocation 节点 k：

M(q_k) qddot_k + h(q_k,qdot_k) - Q(q_k,qdot_k,delta_k,Fx_k) = 0

转向执行器：

tau_delta * delta_dot_k - (delta_cmd_k-delta_k) = 0

如果驱动/制动执行器被显式建模，也必须添加相应等式约束。

可选离散化：
- Hermite-Simpson；
- Radau collocation；
- Legendre collocation。

首版建议使用 CasADi 构造稀疏 NLP，离线以 IPOPT 做数值验证。选择具体配点方法后，应通过网格加密和独立积分确认离散误差。

### 4.4 目标函数

建议目标由以下部分组成：

J = w_p * J_position_jerk
  + w_psi * J_yaw_smooth
  + w_beta * J_articulation_smooth
  + w_delta * J_steering_rate
  + w_u * J_control_effort
  + w_ref * J_reference_tracking
  + w_time * J_duration

其中：
- J_position_jerk：牵引车质心位置 jerk 能量；
- J_yaw_smooth：牵引车/挂车航向变化平滑性；
- J_articulation_smooth：铰接角变化平滑性；
- J_steering_rate：转向变化率代价；
- J_control_effort：驱动/制动和转向命令代价；
- J_reference_tracking：道路走廊或上游轨迹偏差；
- J_duration：时间代价。

各项必须做无量纲化或尺度归一化。权重通过敏感性实验确定，不得直接复制 Tracailer 的小型机器人权重。

### 4.5 硬约束

至少包含：

1. 动力学等式约束；
2. 第五轮几何一致性；
3. 速度、纵向加速度和纵向 jerk；
4. 横摆角速度、侧偏角和横向加速度；
5. 转向角、转向速率及执行器状态；
6. 铰接角和铰接角速度；
7. 各轴轮胎纵横向联合力约束；
8. 轮胎法向载荷非负和轴荷边界；
9. 第五轮作用力边界（在参数/结构数据可用时）；
10. 牵引车与挂车完整车身道路边界；
11. 牵引车与挂车完整车身障碍物碰撞；
12. 起终状态、终端速度和行为规划边界。

所有阈值来自车辆参数、OEM 限制、试验或批准的安全要求。没有可信参数时，约束标记为未配置，优化器不得把它当成已验证通过。

### 4.6 碰撞约束

车身使用真实多边形或经验证的保守包络。牵引车和挂车分别构造车体姿态，挂车位置按第五轮几何计算。

建议：
- 优化中用 ESDF/SDF 或平滑 signed-distance 近似；
- 车身边界采样覆盖角点、侧边和必要的中间点；
- 对时间区间做自适应采样；
- 输出前用独立多边形/扫掠碰撞检查器复核；
- 地图外、未知区域和无梯度区域按配置采取保守不可行策略。

不得只检查牵引车中心或单个圆心。

## 5. 求解流程

1. 获取车辆状态、道路走廊、障碍物和参数版本。
2. 检查状态完整性、坐标系、时间戳和参数有效性。
3. 生成 Kinematic MINCO 初值。
4. 传播挂车姿态并做完整几何碰撞初检。
5. 生成速度曲线和控制初值。
6. 用动态仿真筛查初值。
7. 构造 Joint Dynamic MINCO 稀疏 NLP。
8. 求解并检查 solver status、约束残差和数值条件。
9. 用更细时间网格独立积分/复核动力学。
10. 用独立车身包络检查器复核道路和障碍物碰撞。
11. 检查控制器跟踪可行性。
12. 只有全部硬门禁通过才输出 PASS 轨迹；否则输出结构化失败原因。

## 6. 数值实现与求解器策略

离线参考：
- CasADi + IPOPT；
- 自动微分；
- 稀疏 Jacobian/Hessian；
- 网格加密与多初值实验。

在线候选：
- 稀疏 SQP；
- RTI/SQP；
- 经过性能验证的自定义稀疏求解器。

不得在规格阶段承诺某个求解器能满足车端周期。在线评估必须记录 P50/P95/P99、最大耗时、迭代数、失败率、warm-start 效果和最坏约束残差。

## 7. 与低速规划的关系

低速窄路、倒车和装卸场景可以继续使用 Kinematic MINCO/专用低速规划器；中高速使用 Dynamic Feasibility 或 Joint Dynamic MINCO。两者通过统一的轨迹和车辆状态接口连接，不要求一个模型覆盖所有速度区间。

## 8. 输出轨迹契约

每个轨迹点至少包含：
- time_from_start；
- tractor CG position；
- tractor yaw；
- trailer CG position；
- trailer yaw；
- tractor/trailer velocity；
- longitudinal/lateral acceleration；
- yaw rates；
- steering command and actual steering；
- articulation angle/rate；
- dynamic constraint margins；
- map/vehicle parameter version。

最终轨迹必须附带 feasibility status 和验证报告标识。