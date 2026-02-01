"""
visualization_basic.py - 基础可视化模块
=============================================

本模块包含基础分析图表生成函数 (Fig1-4)：
- Fig1: 系统动力学可视化
- Fig2: TTE 对比与功耗分解
- Fig3: 敏感性分析
- Fig4: 优化建议

作者: MCM2026 Team
更新: 2026-01-31
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns
from simulation_core import run_simulation
from scenarios import SCENARIOS
from power_models import AdvancedPowerModel

# ==========================================
# 配置
# ==========================================

plt.style.use('default')
sns.set_context("paper", font_scale=1.2)
sns.set_style("ticks")
OUTPUT_DIR = 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# Fig 1: 系统动力学可视化
# ==========================================

def fig1_continuous_dynamics():
    """
    展示 SOC, 电压, 温度, 功率随时间的连续变化，体现物理耦合。
    """
    print("Generating Fig 1: System Dynamics...")
    tte, data = run_simulation('Gaming_Heavy', t_env=298.15)
    
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    t = data['time_h']
    
    # SOC
    axs[0,0].plot(t, np.array(data['soc'])*100, 'b-', lw=2)
    axs[0,0].set_ylabel('SOC (%)')
    axs[0,0].set_title('(A) State of Charge (Continuous Decay)')
    axs[0,0].grid(True, alpha=0.3)
    
    # Voltage
    axs[0,1].plot(t, data['voltage'], 'g-', lw=2)
    axs[0,1].axhline(2.75, color='r', linestyle='--', label='Cutoff')
    axs[0,1].set_ylabel('Terminal Voltage (V)')
    axs[0,1].set_title('(B) Voltage Curve (Non-linear)')
    axs[0,1].legend()
    axs[0,1].grid(True, alpha=0.3)
    
    # Temperature
    axs[1,0].plot(t, data['temp_c'], 'r-', lw=2)
    axs[1,0].set_ylabel('Temperature (°C)')
    axs[1,0].set_title('(C) Battery Thermal Behavior')
    axs[1,0].grid(True, alpha=0.3)
    
    # Power
    axs[1,1].plot(t, data['power'], 'k-', lw=2)
    axs[1,1].set_ylabel('Power Consumption (W)')
    axs[1,1].set_title('(D) Power Draw (Thermal Feedback)')
    axs[1,1].grid(True, alpha=0.3)
    axs[1,1].set_xlabel('Time (Hours)')
    axs[1,0].set_xlabel('Time (Hours)')
    
    plt.suptitle(
        f"Continuous-Time Model Dynamics (Gaming Scenario)\n"
        f"Time-to-Empty: {tte:.2f} Hours", 
        fontsize=16
    )
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Fig1_System_Dynamics.png", dpi=300)
    plt.close()
    
    print(f"  → Fig1 saved: TTE = {tte:.2f}h")


# ==========================================
# Fig 2: TTE 对比与功耗分解
# ==========================================

def fig2_tte_comparison_and_drivers():
    """
    比较不同场景的耗尽时间，并分解功耗来源。
    """
    print("Generating Fig 2: TTE & Power Breakdown...")
    scenarios = [
        'Gaming_Heavy', 'Navigation_Outdoor', 
        'Video_WeakSignal', 'Reading_Dark'
    ]
    ttes = []
    
    fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(1, 2)
    
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Plot 1: Discharge Curves
    for sc in scenarios:
        tte, data = run_simulation(sc)
        ttes.append(tte)
        ax1.plot(
            data['time_h'], 
            np.array(data['soc'])*100, 
            label=f"{sc} ({tte:.1f}h)", 
            lw=2
        )
    
    ax1.set_xlabel('Time (Hours)')
    ax1.set_ylabel('SOC (%)')
    ax1.set_title('Time-to-Empty Predictions by Scenario')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Power Breakdown
    model = AdvancedPowerModel()
    dummy_state = np.array([0.5, 308.15, 1.0])  # 35°C
    
    components = ['SoC (CPU)', 'Display', 'Network', 'GPS', 'Other']
    bottoms = np.zeros(len(scenarios))
    
    data_matrix = []
    for sc_name in scenarios:
        cfg = SCENARIOS[sc_name]
        
        # Screen
        p_screen = (model.P_disp_base + 
                   model.P_disp_max * cfg.get('brightness',0) * 
                   cfg.get('pixel_ratio',1))
        
        # CPU
        p_cpu = (model.P_soc_idle + 
                model.P_soc_max * (cfg.get('cpu_load',0)**2.5) + 
                model.Leakage_ref * np.exp(model.Leakage_coef * (35-25)))
        
        # Network
        p_net = 0
        if cfg.get('wifi', False): 
            p_net += 0.4
        if cfg.get('cellular', False): 
            p_net += 0.2 + (4 - cfg.get('signal_bar',4))*0.5
        
        # GPS
        p_gps = model.P_gps if cfg.get('gps',False) else 0
        
        # Other
        p_other = 0.2
        
        data_matrix.append([p_cpu, p_screen, p_net, p_gps, p_other])
        
    data_matrix = np.array(data_matrix).T
    colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#c2c2f0']
    
    for i, comp_row in enumerate(data_matrix):
        ax2.bar(
            scenarios, comp_row, bottom=bottoms, 
            label=components[i], color=colors[i], width=0.6
        )
        bottoms += comp_row
        
    ax2.set_ylabel('Instantaneous Power (W) @ 35°C')
    ax2.set_title('Specific Drivers of Battery Drain')
    ax2.legend(loc='upper right')
    plt.xticks(rotation=15)
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Fig2_TTE_Drivers.png", dpi=300)
    plt.close()
    
    print(f"  → Fig2 saved: TTEs = {[f'{t:.1f}h' for t in ttes]}")


# ==========================================
# Fig 3: 敏感性分析
# ==========================================

def fig3_sensitivity_analysis():
    """
    分析环境温度和信号强度对 TTE 的影响
    """
    print("Generating Fig 3: Sensitivity Analysis...")
    
    # 1. Temperature Sensitivity
    temps = np.linspace(-10, 40, 20)
    tte_temp = []
    for t in temps:
        tte, _ = run_simulation('Gaming_Heavy', t_env=273.15 + t)
        tte_temp.append(tte)
        
    # 2. Signal Sensitivity
    signals = [1, 2, 3, 4]
    tte_sig = []
    for sig in signals:
        tte, _ = run_simulation(
            'Video_WeakSignal', 
            override_params={'signal_bar': sig}
        )
        tte_sig.append(tte)
        
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot Temp
    axs[0].plot(temps, tte_temp, 'o-', color='crimson', lw=2)
    axs[0].set_xlabel('Ambient Temperature (°C)')
    axs[0].set_ylabel('Time to Empty (Hours)')
    axs[0].set_title('Sensitivity: Environmental Temp\n(Scenario: Gaming)')
    axs[0].grid(True)

    # Plot Signal
    axs[1].bar(signals, tte_sig, color='teal', alpha=0.7)
    axs[1].set_xlabel('Signal Strength (Bars)')
    axs[1].set_ylabel('Time to Empty (Hours)')
    axs[1].set_title('Sensitivity: Network Conditions\n(Scenario: Video Stream)')
    axs[1].set_xticks(signals)
    axs[1].set_xticklabels(['1 (Poor)', '2', '3', '4 (Good)'])
    
    # Calculate gain
    gain = (tte_sig[-1] - tte_sig[0]) / tte_sig[0] * 100
    axs[1].text(
        2.5, tte_sig[1], 
        f"+{gain:.1f}% Battery Life\nwith Good Signal", 
        ha='center', fontsize=12, fontweight='bold', color='darkgreen'
    )
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Fig3_Sensitivity.png", dpi=300)
    plt.close()
    
    print(f"  → Fig3 saved: Temp range={temps[0]:.0f}-{temps[-1]:.0f}°C")


# ==========================================
# Fig 4: 优化建议
# ==========================================

def fig4_recommendations():
    """
    以 Tornado Plot 展示用户行为改变带来的收益。
    """
    print("Generating Fig 4: Recommendations...")
    
    base_scenario = 'Navigation_Outdoor'
    base_tte, _ = run_simulation(base_scenario)
    
    interventions = {
        'Reduce Brightness (100%→50%)': {'brightness': 0.5},
        'Turn Off 5G (Use Offline Map)': {'cellular': False, 'gps': True},
        'Disable Background Audio': {'audio': False},
        'Enable Dark Mode (20% Pixels)': {'pixel_ratio': 0.2},
    }
    
    labels = []
    gains = []
    
    for name, params in interventions.items():
        tte, _ = run_simulation(base_scenario, override_params=params)
        gain_min = (tte - base_tte) * 60
        labels.append(name)
        gains.append(gain_min)
        
    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(labels))
    
    bars = ax.barh(y_pos, gains, align='center', color='#4CAF50')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Extra Battery Life Gained (Minutes)')
    ax.set_title(
        f'Recommendation Impact Analysis\n'
        f'(Baseline: {base_scenario}, {base_tte:.1f}h)'
    )
    
    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 5, bar.get_y() + bar.get_height()/2, 
            f'+{int(width)} min', va='center', fontweight='bold'
        )
        
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Fig4_Recommendations.png", dpi=300)
    plt.close()
    
    print(f"  → Fig4 saved: {len(interventions)} recommendations")


# ==========================================
# 批量生成
# ==========================================

def generate_all_basic_figures():
    """生成所有基础图表"""
    print("=== Generating Basic Figures (1-4) ===\n")
    fig1_continuous_dynamics()
    fig2_tte_comparison_and_drivers()
    fig3_sensitivity_analysis()
    fig4_recommendations()
    print("\n✓ Basic figures complete")


if __name__ == "__main__":
    generate_all_basic_figures()
