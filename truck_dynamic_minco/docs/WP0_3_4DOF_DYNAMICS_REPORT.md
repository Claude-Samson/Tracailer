# WP0.3 4-DOF 平面动力学模型验证报告

本报告记录 `truck_dynamic_minco` 中 **WP0.3（单铰接半挂车 4-DOF 平面动力学核心）** 的数学形式、独立参考实现及数值验证证据，对应 `docs/truck_dynamic_minco/04_VALIDATION_PROTOCOL.md` §2.2 与 `07_IMPLEMENTATION_ROADMAP.md` WP0.3 交付要求。

## 1. 动力学方程与核心实现

- **C++17 核心实现**：
  - `truck_dynamic_minco/include/truck_dynamic_minco/vehicle_model/planar_4dof_dynamics.hpp`
  - `truck_dynamic_minco/src/vehicle_model/planar_4dof_dynamics.cpp`
- **广义坐标**：$q = [X_1, Y_1, \psi_1, \psi_2]^T$，挂车质心位置由第五轮几何约束消元 $p_2(q) = p_1 - l_h e(\psi_1) - l_t e(\psi_2)$。
- **拉格朗日形式**：
  $$M(q)\ddot{q} + h(q, \dot{q}) = Q(q, \dot{q}, u)$$
  - 质量矩阵 $M(q) = m_1 J_{p_1}^T J_{p_1} + I_1 e_3 e_3^T + m_2 J_{p_2}(q)^T J_{p_2}(q) + I_2 e_4 e_4^T \in \mathbb{R}^{4\times 4}$；
  - 科氏/离心项 $h(q, \dot{q}) = m_2 J_{p_2}(q)^T \dot{J}_{p_2}(q,\dot{q})\dot{q} \in \mathbb{R}^4$，严格满足能量守恒恒等式 $\dot{q}^T(\frac{1}{2}\dot{M}\dot{q} - h) \equiv 0$；
  - 广义力映射 $Q = \sum_i J_i(q)^T F_i + [0, 0, \tau_1, \tau_2]^T$；
  - 正向动力学采用 `Eigen::LDLT` 分解求解并显式检查 SPD 性质，同时由挂车牛顿第二定律反算第五轮内部约束力 $F_{H,\text{on trailer}} = m_2 \ddot{p}_2 - \sum F_{2,\text{ext}}$ 并提供世界系/牵引车系/挂车系三组投影。

## 2. 独立参考模型与双重交叉核对

`truck_dynamic_minco/python/reference/planar_4dof_reference.py` 提供了两种数学推导路径完全独立的 Python 参考模型：
1. **`SymPyEulerLagrangeReference`**：直接对总动能 $T(q, \dot{q})$ 执行符号偏导 $\frac{d}{dt}\frac{\partial T}{\partial \dot{q}} - \frac{\partial T}{\partial q}$，独立导出 $M(q)$、$h(q,\dot{q})$ 与 $\ddot{q}$。
2. **`NewtonEulerTwoBodyReference`**：不经拉格朗日消元，直接对牵引车与半挂车分别列写 6 个平面刚体牛顿-欧拉方程（含未知第五轮内力 $[F_{Hx}, F_{Hy}]^T$），求解 $6\times 6$ 线性约束系统得到 $[\ddot{q}, F_H]^T$。

## 3. 验证结果汇总（宿主机独立复验）

使用开发参考参数集 `config/provisional_heavy_truck_ref.yaml`（`status: provisional`）：

| 验证项目 | 覆盖范围与方法 | 容差标准（按量纲尺度） | 结果 |
| :--- | :--- | :--- | :--- |
| $M(q)$ 对称性与正定性 | 200 组随机 $q \in [-500,500]^2 \times [-4\pi,4\pi]^2$；`SelfAdjointEigenSolver` + Jacobian 显式构造核对 | 对称 `<1e-14`，最小特征值 `>0`，与 Jacobian 构造差 `<1e-9` | **PASS** |
| 正/逆动力学闭环 | 100 组随机 $(q,\dot{q},Q)$ 往返验证 | 相对残差 `<1e-13` | **PASS** |
| C++ 内置 6 方程牛顿-欧拉核对 | 100 组随机多接触点外力 + 外加横摆力矩，逐项核对牵引车/挂车平动与转动方程及 $F_H$ 作用力-反作用力一致 | 平动 `<1e-8 N`，转动 `<1e-7 N·m` | **PASS** |
| 零外力无阻尼能量守恒与步长收敛 | RK4 积分 $T=3.0\text{ s}$，步长 $\Delta t = 0.02, 0.01, 0.005\text{ s}$ | $\Delta t=0.005\text{ s}$ 相对能量漂移 `<1e-10`，步长减半误差收敛比 `>12x`（理论 $16\times$） | **PASS** |
| 车轮坐标系力符号物理检查 | 驱动前加速、前轴左向侧向力（逆时针偏航）、挂车轴左向侧向力（顺时针偏航） | 与物理方向及 $m_2 a_x$ 解析解一致 | **PASS** |
| Python SymPy + 6×6 Newton-Euler 双重交叉核对 | `pytest` 4 组随机种子 × 10 组随机工况（40 组）对比编译后 `dynamics_eval_cli` | 相对误差：`M < 1e-14`、`h < 1e-13`、`T < 1e-14`、`qddot/F_H/a2 < 1e-12` | **PASS (8/8)** |
| 零 ROS 依赖检查 | `ldd test_planar_4dof_dynamics \| grep -i ros` | 无任何 ROS 动态库依赖 | **PASS** |

## 4. 已知限制

- 本阶段仅验证刚体 4-DOF 平面动力学方程骨架与广义力映射，尚未接入轮胎侧偏/摩擦圆饱和力、准静态载荷转移和转向执行器响应（将在 **Wave 3 / WP0.4** 完成）。
- 当前验证基于 `provisional_heavy_truck_ref.yaml` 开发参考参数，实车动力学有效性需在 **WP0.5** 使用实车参数与实车行程日志完成 G0 验收。
