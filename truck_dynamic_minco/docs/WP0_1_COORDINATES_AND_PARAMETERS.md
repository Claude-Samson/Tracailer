# WP0.1 坐标系、车辆几何与参数契约说明

本文档对应 `docs/truck_dynamic_minco/07_IMPLEMENTATION_ROADMAP.md` 中 **WP0.1** 与 **WP0.2** 的工程落地契约，冻结独立 C++17 核心库 `truck_dynamic_minco` 的坐标系、单位制、参数字典、上游 `Tracailer` 参考点映射以及当前缺失实车参数清单。

## 1. 坐标系与符号约定（冻结）

- **世界坐标系 $W$**：右手系，$X$ 向前参考方向，$Y$ 向左，$Z$ 向上。
- **车体坐标系（牵引车 / 挂车各自以本刚体质心 CG 为原点）**：$x$ 沿车体向前，$y$ 向左，$z$ 向上。
- **航向角 $\psi_1, \psi_2$**：从世界 $X$ 轴逆时针为正（弧度 `rad`）。
- **铰接角 $\beta = \psi_1 - \psi_2$**：左折（牵引车相对挂车向左偏）为正，内部不做隐式裁剪。
- **前轮等效转角 $\delta$**：向左转为正（弧度 `rad`），非方向盘角（方向盘角到前轮转角经 `steering_ratio` 映射）。
- **统一单位制**：全库严格采用 SI（`m`, `kg`, `s`, `rad`, `N`, `N/rad`, `kg*m^2`）。YAML 加载器对非法单位（例如把角度值 `30.0` 误填入 `max_steer_angle_rad`）与缺失/占位符字段一律报错拒绝，禁止静默使用默认值。

## 2. 单铰接几何拓扑与第五轮约束

```text
           挂车轴组 (x_ta < 0)      挂车质心 CG2        第五轮 H          牵引车驱动轴 (x_dr < 0)  牵引车质心 CG1   前转向轴 (x_f > 0)
   <=============|======================o================*=======================|=====================o===============|========> +x
                 |<------- b_t -------->|<----- l_t ---->|<--- L_tail_equiv ---->|
                                                         |<---------- l_h ---------------------------->|
                                                                                 |<------- b_r ------->|<----- a_f ---->|
```

> 注：当第五轮位于牵引车驱动轴组中心**前方**（现代 6×4 重卡常见布置）时，$l_h < b_r$，此时对应的上游等效偏置 $L_{\text{tail,equiv}} = l_h + x_{dr} = l_h - b_r < 0$；这正是不能把上游 `Ltail` 直接套用到质心坐标系的原因。

核心几何约束（广义坐标 $q = [X_1, Y_1, \psi_1, \psi_2]^T$）：
- 牵引车侧第五轮：$p_{H,1}(q) = p_1 - l_h e(\psi_1)$
- 挂车侧第五轮：$p_{H,2}(p_2, \psi_2) = p_2 + l_t e(\psi_2)$
- 挂车质心：$p_2(q) = p_1 - l_h e(\psi_1) - l_t e(\psi_2)$
- 与上游 `Tracailer`（`src/planner/include/planner/trailer.hpp`）后轴参考点映射：
  - $L_{\text{tail,equiv}} = l_h + x_{dr}$
  - $L_{\text{head,equiv}} = l_t - x_{ta} = l_t + b_t$
  - 在低速无侧偏极限（驱动轴与挂车轴横向速度均为 0）下，精确退化为 `trailer.hpp:478` 运动学公式。

## 3. 参数字典与配置治理

- **冻结 Schema**：`truck_dynamic_minco/config/vehicle_parameters_schema.yaml`（含全部必填项及 `REQUIRED` 占位，直接加载会被校验器拒绝）。
- **开发测试用临时参数**：`truck_dynamic_minco/config/provisional_heavy_truck_ref.yaml`，显式标记 `provenance.status: provisional` 与 `allow_for_hard_constraints: false`。
- **强约束门禁**：`isEligibleForHardConstraints(params)` 仅在 `status == verified && allow_for_hard_constraints == true` 时返回 `true`，且校验器禁止 `provisional` / `unverified` 配置把 `allow_for_hard_constraints` 设为 `true`。

## 4. 当前待补充实车参数清单（G0 前置）

以下字段目前仅在 `provisional_heavy_truck_ref.yaml` 中使用开发占位值，实车 G0 验收前须由 CAD、称重、轴荷与辨识试验替换：
1. 牵引车/挂车真实整备与各载荷工况质量（`tractor_mass_kg`, `trailer_mass_kg`）及各轴静态轴荷称重记录；
2. 牵引车质心到前轴/驱动轴组/第五轮精确坐标（`a_f`, `b_r`, `l_h`）及挂车质心到第五轮/挂车轴组精确坐标（`l_t`, `b_t`）；
3. 牵引车/挂车真实质心高度（`tractor_cg_height_m`, `trailer_cg_height_m`）及横摆转动惯量（`I1z`, `I2z`）；
4. 实车车身外轮廓多边形顶点（`tractor_body_polygon_m`, `trailer_body_polygon_m`）；
5. 各轴组辨识侧偏刚度、线性区上限、驱动/制动力能力与制动分配系数；
6. 转向执行器实测时间常数、延迟、转向比与转角/转速硬限幅。
