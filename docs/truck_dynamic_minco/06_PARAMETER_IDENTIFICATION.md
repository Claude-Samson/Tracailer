# Vehicle Parameter Identification and Configuration Governance

## 1. 目标

建立可追溯的车辆参数集，为动力学仿真、Dynamic Feasibility 和 Joint Dynamic MINCO 提供可信输入。

项目背景中的 49 t、牵引车头约 7.5 m、挂车约 13 m 不能替代完整参数。不得通过平均分配总质量或按外形长度比例推算质心、轴荷、惯量和轮胎参数。

每个参数必须记录：
- 名称、符号、SI 单位；
- 数值和适用车辆配置；
- 来源（OEM/CAD/称重/实测/辨识/假设）；
- 测量或辨识日期；
- 适用载荷和轮胎条件；
- 置信区间/标准差；
- 版本号和校验和；
- 是否允许用于规划硬约束。

## 2. 参数分组

### 2.1 几何参数

| 参数 | 符号 | 单位 | 来源 |
|---|---|---|---|
| 牵引车质心至第五轮 | l_h | m | CAD/实车测量 |
| 挂车质心至第五轮 | l_t | m | CAD/称重/测量 |
| 牵引车前轴位置 | a_f | m | CAD/测量 |
| 牵引车驱动轴组位置 | b_r | m | CAD/测量 |
| 挂车轴组相对质心位置 | b_t | m | CAD/测量 |
| 牵引车宽度/前后悬 | — | m | 车身图纸 |
| 挂车宽度/长度/前后悬 | — | m | 车身图纸 |
| 各轴轮距 | t_i | m | OEM/测量 |
| 轮胎有效半径 | R_i | m | OEM/测量 |

### 2.2 质量与惯量

| 参数 | 符号 | 单位 | 来源 |
|---|---|---|---|
| 牵引车质量 | m1 | kg | 称重 |
| 挂车质量（含载荷） | m2 | kg | 称重 |
| 牵引车质心位置/高度 | CG1 | m | CAD/称重/试验 |
| 挂车质心位置/高度 | CG2 | m | CAD/称重/试验 |
| 牵引车横摆惯量 | I1z | kg m² | CAD/摆振试验 |
| 挂车横摆惯量 | I2z | kg m² | CAD/摆振试验 |
| 轴组静态法向载荷 | Fz0_i | N | 轴荷称重 |

质量和惯量必须覆盖空载、典型载荷和允许载荷分布。若规划器只支持某个载荷区间，必须在参数契约中明确。

### 2.3 轮胎参数

- 各轴等效侧偏刚度；
- 纵向力-滑移率特性（若使用）；
- 非线性轮胎模型参数；
- 附着系数范围；
- 轮胎半径、滚阻；
- 轮胎压力/温度/磨损适用范围；
- 载荷敏感性参数。

侧偏刚度必须按轴组和载荷辨识。牵引车前轴、驱动轴组和挂车轴组不能默认共用一个参数。

### 2.4 执行器参数

- 方向盘角到前轮等效转角映射；
- 转向角上限；
- 转向速率上限；
- 转向执行器时间常数/延迟；
- 转向死区和迟滞（若显著）；
- 驱动/制动最大纵向力；
- 制动建立/释放响应；
- 轴间驱动/制动力分配；
- 执行器限幅和故障状态。

### 2.5 侧倾/载荷转移参数

- 牵引车/挂车质心高度；
- 各轴轮距；
- 悬架侧倾刚度和阻尼；
- 侧倾中心位置；
- 左右轮法向载荷分配；
- 轴组间载荷转移分配。

这些参数是侧倾扩展所需，不应以一个任意 LTR 阈值替代完整模型。

## 3. 辨识方法

### 3.1 几何与质量

- CAD/车身图纸优先；
- 通过称重获得总质量和轴荷；
- 通过定位测量确定第五轮、质心估计点和轴组位置；
- 通过 CAD 质量属性或摆振试验估计横摆惯量；
- 对每种载荷配置单独生成参数集。

### 3.2 轮胎侧偏刚度

采用低到中等侧偏范围内的受控转向试验，结合速度、横摆角速度、横向加速度、实际转角和轴荷进行辨识。用独立数据集验证，报告参数相关性和置信区间。

线性模型只允许在其辨识有效区间内使用。进入饱和区后必须使用经过验证的非线性模型。

### 3.3 执行器

通过阶跃、斜坡和频率响应试验估计：
- 一阶/二阶响应；
- 延迟；
- 限幅；
- 速率限制；
- 死区/迟滞。

命令转角与实际前轮角必须区分。

### 3.4 附着与载荷转移

附着估计应携带置信度和时间戳。低置信度时使用保守边界或进入 UNCERTAIN。载荷转移参数应通过悬架/OEM 数据、轴荷测量或专门试验获得。

## 4. 参数配置文件规范

配置采用版本化 YAML/JSON。示例仅定义字段，不包含虚构物理数值：

~~~yaml
schema_version: 1
vehicle_id: REQUIRED
parameter_set_id: REQUIRED
valid_from: REQUIRED
source_revision: REQUIRED

geometry:
  tractor_cg_to_hitch_m: REQUIRED
  trailer_cg_to_hitch_m: REQUIRED
  tractor_front_axle_x_m: REQUIRED
  tractor_drive_axle_group_x_m: REQUIRED
  trailer_axle_group_x_m: REQUIRED
  tractor_body_polygon_m: REQUIRED
  trailer_body_polygon_m: REQUIRED

mass_properties:
  tractor_mass_kg: REQUIRED
  trailer_mass_kg: REQUIRED
  tractor_yaw_inertia_kgm2: REQUIRED
  trailer_yaw_inertia_kgm2: REQUIRED
  tractor_cg_height_m: REQUIRED
  trailer_cg_height_m: REQUIRED

tires:
  tractor_front: REQUIRED
  tractor_drive_group: REQUIRED
  trailer_axle_group: REQUIRED

actuators:
  steering: REQUIRED
  propulsion: REQUIRED
  braking: REQUIRED

road:
  friction_estimate: REQUIRED
  friction_confidence: REQUIRED

provenance:
  source_documents: REQUIRED
  measurement_date: REQUIRED
  calibration_version: REQUIRED
  uncertainty: REQUIRED
~~~

实际 YAML 不应使用字符串 REQUIRED 作为可运行数值。加载器必须拒绝缺失、非有限、单位不匹配或超出物理合理范围的参数。

## 5. 参数质量门禁

- 所有硬约束依赖参数必须有可信来源；
- 未辨识参数必须显式标注为 provisional；
- provisional 参数只能用于探索性仿真，不能支撑实车 PASS；
- 质量、几何和惯量应满足内部一致性检查；
- 参数版本变更必须触发相关模型和规划回归；
- 路面附着估计必须带时间戳和置信度；
- 车辆载荷配置改变时必须切换对应参数集或进入不确定状态。

## 6. 交付物

P0 参数工作包至少交付：
1. 参数字典；
2. 车辆几何图和坐标系图；
3. 称重/轴荷记录；
4. 轮胎参数辨识报告；
5. 转向/制动执行器辨识报告；
6. 参数置信区间；
7. 版本化配置文件；
8. 独立验证数据清单。