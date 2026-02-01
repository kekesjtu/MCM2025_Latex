# Product - 电池仿真核心模块

电池仿真系统的核心代码，用于预测智能手机电池续航时间和分析电池老化。

## 📁 文件结构（已重构）

```
product/
├── 核心模块
│   ├── battery_physics.py          # 锂离子电池物理模型 (150行)
│   ├── scenarios.py                # 场景配置 (100行) ⭐新增
│   ├── power_models.py             # 功耗计算模型 (200行) ⭐新增
│   ├── markov_models.py            # 马尔可夫链模型 (350行) ⭐新增
│   ├── power_generator.py          # 功耗序列生成器 (200行) ⭐新增
│   ├── power_profile.py            # 统一入口（兼容性） ⭐重构
│   └── simulation_core.py          # 仿真求解器 (350行)
│
├── 可视化模块
│   ├── visualization_basic.py      # 基础图表 (Fig1-4) (250行)
│   └── visualization_advanced.py   # 高级图表 (Fig5-9) (450行)
│
├── 分析模块
│   └── analysis_special_cases.py   # 特殊场景分析 (151行)
│
├── 主程序
│   └── main.py                     # 统一入口 (150行)
│
└── README.md                       # 本文档
```

## 🔋 核心模块说明

### 1. battery_physics.py (150行)

**锂离子电池物理模型**

- 开路电压 (OCV) 曲线
- 内阻模型 (Arrhenius + SOC)
- 热模型 (焦耳热 + 散热)
- 老化模型 (日历 + 循环)

### 2. scenarios.py (100行) ⭐ 新增

**使用场景配置**

- SCENARIOS 字典：8 种预定义场景
- 场景分组和描述
- 场景功耗估算

### 3. power_models.py (200行) ⭐ 新增

**功耗计算模型**

- AdvancedPowerModel 类
- 多组件功耗: CPU, 屏幕, 网络, GPS
- 温度-功耗耦合

### 4. markov_models.py (350行) ⭐ 新增

**马尔可夫链行为模型**

- MarkovScenarioModel: 基础马尔可夫链
- Ti8. visualization_basic.py (250行)
- 用户画像配置

### 5. power_generator.py (200行) ⭐ 新增

**功耗序列生成器**

- MarkovPowerGenerator 类
- 时序数据生成
- 蒙特9. visualization_advanced.py (450行)

### 6. power_profile.py ⭐ 重构

**统一入口（兼容性模块）**
重新导出所有拆分后的子模块。

### 7. simulation_core.py (350行)

**仿真求解器引擎**

- RK4 积分器
- 固定/马尔可夫仿真
- 蒙特卡洛分析

## 📊 可视化模块

### 4. visualization_basic.py (250行) ⭐ 新增

**基础图表 (Fig1-4)**

- Fig1: 系统动力学
- Fig2: TTE 对比 & 功耗分解
- Fig3: 敏感性分析
- Fig4: 优化建议

### 5. visualization_advanced.py (450行) ⭐ 新增

**高级图表 (Fig5-9)**

- Fig5: 马尔可夫仿真
- Fig6: 蒙特卡洛分布
- Fig7: 转移矩阵
- Fig8: 用户画像对比
- Fig9: MC 用户对比

### 10. analysis_special_cases.py (151行)

**特殊场景分析**

- 低温性能分析
- 循环寿命预测

## 🚀 使用方法

### 运行完整仿真

```bash
python main.py              # 生成所有图表
python main.py --basic      # 仅基础图表
python main.py --advanced   # 仅高级图表
```

### 单独运行模块

```bash
python visualization_basic.py       # 仅 Fig1-4
python visualization_advanced.py    # 仅 Fig5-9
python analysis_special_cases.py    # 特殊分析
```

### 编程接口

```python
# 新代码（推荐）
from scenarios import SCENARIOS
from power_models import AdvancedPowerModel
from markov_models import MarkovScenarioModel

# 旧代码（兼容）
from power_profile import SCENARIOS, AdvancedPowerModel
```

## 📊 输出文件

所有图表输出到 `output/` 目录：

- `Fig1_System_Dynamics.png`
- `Fig2_TTE_Drivers.png`
- `Fig3_Sensitivity.png`
- `Fig4_Recommendations.png`
- `Fig5_Markov_Simulation.png`
- `Fig6_Monte_Carlo_TTE.png`
- `Fig7_Markov_Analysis.png`
- `Fig8_User_Profile.png`
- `Fig9_MC_Comparison.png`
- `Analysis_LowTemp.png`
- `Analysis_CycleLife.png`

## 📚 模块依赖

```
main.py
├─→ visualization_basic.py
│       └─→ simulation_core.py
│               ├─→ battery_physics.py
│               └─→ power_profile.py
├─→ visualization_advanced.py
│       └─→ simulation_core.py
└─→ analysis_special_cases.py
```

## 🔧 重构说明

原 `main_simulation.py` (1120行) 拆分为 4 个模块：

| 新模块                      | 行数 | 职责       |
| --------------------------- | ---- | ---------- |
| `simulation_core.py`        | ~350 | 求解器引擎 |
| `visualization_basic.py`    | ~250 | 基础图表   |
| `visualization_advanced.py` | ~450 | 高级图表   |
| `main.py`                   | ~150 | 统一入口   |

**优势:**

- ✅ 单文件 < 500 行
- ✅ 模块职责清晰
- ✅ 易于维护和测试
