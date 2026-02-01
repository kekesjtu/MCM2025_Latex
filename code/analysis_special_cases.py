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

def analyze_aging_factors():
    print("Running Analysis 2: Cycle Life Predictions (Discharge Impact)...")
    
    # 定义对比场景 (只关注放电)
    # 1C 约等于 4V * 4A = 16W (瞬间峰值)，平均约 12W
    # 0.2C 约等于 3W
    scenarios = [
        {'name': 'Mild Use (25°C)',  'temp': 25, 'power': 2.0},  # 网页浏览
        {'name': 'Gaming (25°C)',    'temp': 25, 'power': 6.0},  # 游戏 (高倍率)
        {'name': 'Winter Use (-10°C)','temp': -10,'power': 3.0}, # 低温 (虽然化学慢，但阻抗大可能导致局部析锂，但在此模型中主要表现为日历老化减缓)
    ]
    
    names = []
    cycles_list = []
    
    for case in scenarios:
        cycles = estimate_cycle_life(case['temp'], case['power'])
        names.append(case['name'])
        cycles_list.append(cycles)
        print(f"  -> {case['name']:<20} : Est. {int(cycles)} cycles")
        
    # 绘图
    plt.figure(figsize=(9, 6))
    # 颜色映射：绿->黄->红
    colors = ['#2ecc71', '#f1c40f', '#e74c3c', '#3498db']
    bars = plt.bar(names, cycles_list, color=colors, alpha=0.85, width=0.6)
    
    plt.ylabel('Estimated Cycles (to 80% SOH)')
    plt.title('Impact of Discharge Scenarios on Battery Life')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    # 在柱子上标数值
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x()+bar.get_width()/2, h + 10, f"{int(h)}", 
                 ha='center', fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Analysis_CycleLife.png", dpi=300)

if __name__ == "__main__":
    analyze_low_temp_performance()
    print("-" * 30)
    analyze_aging_factors()