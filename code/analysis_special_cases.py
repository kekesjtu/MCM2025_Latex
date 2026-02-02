"""
analysis_special_cases.py - 特殊场景分析模块
=============================================

本模块专注于分析电池在特殊工况下的性能表现：

分析任务:
---------
1. 低温带载能力分析
   - 不同温度下的放电曲线
   - 电压崩溃点识别

2. 循环寿命预测
   - 不同使用场景对电池老化的影响
   - SOH 衰减速率估算

输出:
-----
- Analysis_LowTemp.png: 低温性能图
- Analysis_CycleLife.png: 循环寿命对比图

作者: MCM2026 Team
更新: 2026-01-31
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from battery_physics import LiIonBattery
from scenarios import SCENARIOS
from power_models import AdvancedPowerModel

# ==========================================
# 全局配置
# ==========================================

plt.style.use('default')
sns.set_context("paper", font_scale=1.2)
sns.set_style("whitegrid")
OUTPUT_DIR = 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 工具函数
# ==========================================
def step_physics(battery, t, state, dt, power_watts):
    """RK4 积分步"""
    def derivatives(t_curr, s_curr, p_curr):
        return battery.compute_derivatives(t_curr, s_curr, p_curr)

    k1, _, _, ok1 = derivatives(t, state, power_watts)
    if not ok1: return state, 0, 0, False
    
    k2, _, _, _ = derivatives(t, state + k1*dt/2, power_watts)
    k3, _, _, _ = derivatives(t, state + k2*dt/2, power_watts)
    k4, _, _, _ = derivatives(t, state + k3*dt, power_watts)
    
    new_state = state + (k1 + 2*k2 + 2*k3 + k4) * dt / 6
    _, I, V, ok = derivatives(t+dt, new_state, power_watts)
    return new_state, I, V, ok

# ==========================================
# 任务 1: 低温带载能力分析 (不变，保留供参考)
# ==========================================
def analyze_low_temp_performance():
    print("Running Analysis 1: Low Temperature & Voltage Collapse...")
    temps = [25, 0, -10, -20]
    target_load_watts = 4.0 
    
    plt.figure(figsize=(10, 6))
    for T_c in temps:
        T_k = 273.15 + T_c
        battery = LiIonBattery(T_env=T_k)
        state = np.array([1.0, T_k, 1.0])
        
        soc_hist, v_hist = [], []
        dt = 1.0; t = 0
        
        while state[0] > 0:
            new_state, I, V, ok = step_physics(battery, t, state, dt, target_load_watts)
            soc_hist.append(state[0]*100)
            v_hist.append(V)
            if not ok or V < 2.75: break
            state = new_state
            t += dt
            
        plt.plot(soc_hist, v_hist, label=f'{T_c}°C (End: {state[0]*100:.1f}%)', lw=2)

    plt.axhline(2.75, color='r', linestyle='--', label='Cutoff (2.75V)')
    plt.xlabel('SOC (%)'); plt.ylabel('Voltage (V)')
    plt.title('Analysis 1: Low Temp Voltage Collapse')
    plt.gca().invert_xaxis()
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Analysis_LowTemp.png", dpi=300)

# ==========================================
# 任务 2: 循环寿命预测 (重点修正)
# ==========================================
def estimate_cycle_life(temp_c, load_power_w):
    """
    仅模拟放电过程的损耗，并据此推算寿命。
    忽略充电过程（假设充电条件理想且一致，仅比较放电工况的影响）。
    """
    T_k = 273.15 + temp_c
    battery = LiIonBattery(T_env=T_k)
    
    # 状态: [SOC=100%, T, SOH=100%]
    state = np.array([1.0, T_k, 1.0])
    dt = 2.0 # 步长
    t = 0
    soh_start = state[2]
    
    # 放电直到 SOC=0 或 截止
    while state[0] > 0.001:
        new_state, I, V, ok = step_physics(battery, t, state, dt, load_power_w)
        if not ok or V < 2.75: break
        state = new_state
        t += dt
        
    soh_end = state[2]
    
    # 单次放电损耗
    loss_discharge = soh_start - soh_end
    
    # 估算每个完整循环 (Charge + Discharge) 的损耗
    # 假设：充电损耗是固定的（因为我们只改变放电条件）
    loss_per_cycle = loss_discharge + 1e-7
    
    if loss_per_cycle <= 0: return 9999
    
    # 寿命终止于 80% SOH (即 0.2 的损耗预算)
    return 0.2 / loss_per_cycle


def estimate_cycle_life_markov(temp_c, user_type='default'):
    """
    使用马尔可夫链模拟动态用户行为的循环寿命估算
    
    Parameters:
    -----------
    temp_c : float
        环境温度 (°C)
    user_type : str
        用户类型: 'default', 'heavy', 'light'
    
    Returns:
    --------
    cycles : float
        估计循环寿命
    """
    from markov_models import MarkovScenarioModel
    
    T_k = 273.15 + temp_c
    battery = LiIonBattery(T_env=T_k)
    power_model = AdvancedPowerModel()
    
    # 根据用户类型配置马尔可夫模型
    if user_type == 'heavy':
        P = MarkovScenarioModel.get_heavy_user_matrix()
        durations = MarkovScenarioModel.get_heavy_user_durations()
    elif user_type == 'light':
        P = MarkovScenarioModel.get_light_user_matrix()
        durations = MarkovScenarioModel.get_light_user_durations()
    else:
        P = None
        durations = None
    
    markov = MarkovScenarioModel(transition_matrix=P, state_durations=durations)
    markov.initialize(seed=42)
    
    # 状态: [SOC=100%, T, SOH=100%]
    state = np.array([1.0, T_k, 1.0])
    dt = 2.0
    t = 0
    soh_start = state[2]
    
    # 动态功耗放电
    while state[0] > 0.001:
        # 马尔可夫链决定当前场景
        scenario_name, _ = markov.step(dt)
        cfg = SCENARIOS.get(scenario_name, SCENARIOS['Idle'])
        power = power_model.calculate_power(t, state, cfg)
        
        new_state, I, V, ok = step_physics(battery, t, state, dt, power)
        if not ok or V < 2.75: break
        state = new_state
        t += dt
    
    soh_end = state[2]
    loss_discharge = soh_start - soh_end
    loss_per_cycle = loss_discharge + 1e-7
    
    if loss_per_cycle <= 0: return 9999
    return 0.2 / loss_per_cycle


def analyze_aging_factors():
    """
    分析6种场景对电池循环寿命的影响:
    1. 持续游戏 (25°C)
    2. 持续轻度使用 (25°C) 
    3. 长期低温使用 (-10°C)
    4. 长期高温使用 (35°C)
    5. 轻度用户动态使用 (25°C)
    6. 重度用户动态使用 (25°C)
    """
    print("Running Analysis 2: Cycle Life Predictions (6 Scenarios)...")
    
    # 获取Gaming和Reading场景的功率
    power_model = AdvancedPowerModel()
    dummy_state = np.array([0.5, 298.15, 1.0])
    
    gaming_power = power_model.calculate_power(0, dummy_state, SCENARIOS['Gaming_Heavy'])
    reading_power = power_model.calculate_power(0, dummy_state, SCENARIOS['Reading_Dark'])
    
    print(f"  Gaming Power: {gaming_power:.2f}W, Reading Power: {reading_power:.2f}W")
    
    # 6种场景配置
    scenarios = [
        # 场景1: 持续游戏
        {'name': 'Gaming\n(25°C)', 'type': 'constant', 'temp': 25, 'power': gaming_power, 'color': '#e74c3c'},
        # 场景2: 持续轻度使用
        {'name': 'Reading\n(25°C)', 'type': 'constant', 'temp': 25, 'power': reading_power, 'color': '#2ecc71'},
        # 场景3: 低温使用 (轻度功耗)
        {'name': 'Low Temp\n(-10°C)', 'type': 'constant', 'temp': -10, 'power': 2.5, 'color': '#3498db'},
        # 场景4: 高温使用 (轻度功耗)
        {'name': 'High Temp\n(35°C)', 'type': 'constant', 'temp': 35, 'power': 2.5, 'color': '#e67e22'},
        # 场景5: 轻度用户动态
        {'name': 'Light User\n(Dynamic)', 'type': 'markov', 'temp': 25, 'user': 'light', 'color': '#27ae60'},
        # 场景6: 重度用户动态
        {'name': 'Heavy User\n(Dynamic)', 'type': 'markov', 'temp': 25, 'user': 'heavy', 'color': '#c0392b'},
    ]
    
    names = []
    cycles_list = []
    colors = []
    
    for case in scenarios:
        if case['type'] == 'constant':
            cycles = estimate_cycle_life(case['temp'], case['power'])
        else:  # markov
            cycles = estimate_cycle_life_markov(case['temp'], case['user'])
        
        names.append(case['name'])
        cycles_list.append(cycles)
        colors.append(case['color'])
        print(f"  -> {case['name'].replace(chr(10), ' '):<25} : Est. {int(cycles)} cycles")
    
    # 绘图
    plt.figure(figsize=(12, 6))
    bars = plt.bar(names, cycles_list, color=colors, alpha=0.85, width=0.65, edgecolor='black', linewidth=0.8)
    
    plt.ylabel('Estimated Cycles (to 80% SOH)', fontsize=12)
    plt.xlabel('Usage Scenario', fontsize=12)
    plt.title('Impact of Usage Patterns and Temperature on Battery Cycle Life', fontsize=14, fontweight='bold')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    # 在柱子上标数值
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, h + 15, f"{int(h)}", 
                 ha='center', fontweight='bold', fontsize=11)
    
    # 添加分组标注
    plt.axvline(x=1.5, color='gray', linestyle=':', alpha=0.5)
    plt.axvline(x=3.5, color='gray', linestyle=':', alpha=0.5)
    
    plt.text(0.5, max(cycles_list)*0.95, 'Constant Load', ha='center', fontsize=9, style='italic', alpha=0.7)
    plt.text(2.5, max(cycles_list)*0.95, 'Temperature Effect', ha='center', fontsize=9, style='italic', alpha=0.7)
    plt.text(4.5, max(cycles_list)*0.95, 'Dynamic Profile', ha='center', fontsize=9, style='italic', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Analysis_CycleLife.png", dpi=300)
    plt.savefig(f"figures/Analysis_CycleLife.png", dpi=300)
    print(f"  Saved to {OUTPUT_DIR}/Analysis_CycleLife.png and figures/Analysis_CycleLife.png")

if __name__ == "__main__":
    analyze_low_temp_performance()
    print("-" * 30)
    analyze_aging_factors()