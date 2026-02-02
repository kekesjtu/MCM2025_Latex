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
    比较所有场景的耗尽时间，分解功耗来源，并展示信号和亮度的灵敏度。
    
    布局 2x2:
    - (A) 所有场景 TTE 对比条形图
    - (B) 功耗组成堆叠图
    - (C) 信号强度灵敏度对比
    - (D) 屏幕亮度灵敏度对比
    """
    print("Generating Fig 2: TTE & Power Breakdown (Enhanced)...")
    
    # 使用所有定义的场景
    all_scenarios = list(SCENARIOS.keys())
    model = AdvancedPowerModel()
    
    # ===== 计算所有场景的 TTE 和功耗分解 =====
    ttes = []
    power_breakdown = []
    
    for sc_name in all_scenarios:
        # 计算 TTE
        tte, _ = run_simulation(sc_name)
        ttes.append(tte)
        
        # 计算功耗分解
        cfg = SCENARIOS[sc_name]
        T_celsius = 35.0  # 假设 35°C
        
        # CPU 功耗
        cpu_load = cfg.get('cpu_load', 0.0)
        p_dynamic = model.P_soc_max * (cpu_load ** 2.5)
        p_leakage = model.Leakage_ref * np.exp(model.Leakage_coef * (T_celsius - 25.0))
        p_cpu = model.P_soc_idle + p_dynamic + p_leakage
        
        # 屏幕功耗
        brightness = cfg.get('brightness', 0.0)
        pixel_ratio = cfg.get('pixel_ratio', 0.8)
        p_screen = model.P_disp_base + model.P_disp_max * brightness * pixel_ratio
        
        # 网络功耗
        p_net = 0
        if cfg.get('wifi', False):
            p_net += model.P_wifi_base + model.P_wifi_tx * 0.5
        if cfg.get('cellular', False):
            signal_bar = cfg.get('signal_bar', 4)
            signal_penalty = 1.0 + (4 - signal_bar) * 0.5
            p_net += model.P_cell_idle + 0.2 * signal_penalty
            if cfg.get('call_active', False):
                p_net += 1.0 * signal_penalty
        
        # GPS 和音频
        p_gps = model.P_gps if cfg.get('gps', False) else 0
        p_audio = model.P_audio if cfg.get('audio', False) else 0
        
        power_breakdown.append([p_cpu, p_screen, p_net, p_gps, p_audio])
    
    power_breakdown = np.array(power_breakdown)
    total_power = power_breakdown.sum(axis=1)
    
    # ===== 创建 2x2 图表 =====
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    
    # 场景短名称（用于显示）
    short_names = ['Idle', 'Read', 'Social', 'Call', 'Video', 'Gaming', 'Nav', 'WeakSig']
    
    # ----- (A) TTE 条形图 -----
    ax_a = axs[0, 0]
    colors_tte = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(all_scenarios)))[::-1]
    bars = ax_a.bar(short_names, ttes, color=colors_tte, edgecolor='black', linewidth=0.8)
    ax_a.set_ylabel('Time-to-Empty (Hours)', fontsize=12)
    ax_a.set_title('(A) Battery Life Comparison Across All Scenarios', fontsize=13, fontweight='bold')
    ax_a.set_ylim(0, max(ttes) * 1.15)
    ax_a.grid(axis='y', alpha=0.3)
    
    # 添加数值标签
    for bar, tte in zip(bars, ttes):
        ax_a.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, 
                 f'{tte:.1f}h', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # ----- (B) 功耗堆叠图 -----
    ax_b = axs[0, 1]
    components = ['CPU/GPU', 'Display', 'Network', 'GPS', 'Audio']
    colors_comp = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    
    bottoms = np.zeros(len(all_scenarios))
    for i, (comp_name, color) in enumerate(zip(components, colors_comp)):
        ax_b.bar(short_names, power_breakdown[:, i], bottom=bottoms, 
                label=comp_name, color=color, edgecolor='white', linewidth=0.5)
        bottoms += power_breakdown[:, i]
    
    ax_b.set_ylabel('Instantaneous Power (W)', fontsize=12)
    ax_b.set_title('(B) Power Consumption Breakdown by Component', fontsize=13, fontweight='bold')
    ax_b.legend(loc='upper left', fontsize=10)
    ax_b.grid(axis='y', alpha=0.3)
    
    # 添加总功耗标签
    for j, (name, total) in enumerate(zip(short_names, total_power)):
        ax_b.text(j, total + 0.15, f'{total:.1f}W', ha='center', fontsize=9, fontweight='bold')
    
    # ----- (C) 信号强度灵敏度 -----
    ax_c = axs[1, 0]
    signal_levels = [1, 2, 3, 4]
    signal_labels = ['1 Bar\n(Poor)', '2 Bars', '3 Bars', '4 Bars\n(Good)']
    tte_by_signal = []
    
    for sig in signal_levels:
        tte_sig, _ = run_simulation('Video_Streaming', override_params={
            'cellular': True, 'wifi': False, 'signal_bar': sig
        })
        tte_by_signal.append(tte_sig)
    
    colors_sig = ['#c0392b', '#e67e22', '#27ae60', '#16a085']
    bars_sig = ax_c.bar(signal_labels, tte_by_signal, color=colors_sig, 
                        edgecolor='black', linewidth=0.8, width=0.6)
    ax_c.set_ylabel('Time-to-Empty (Hours)', fontsize=12)
    ax_c.set_xlabel('Cellular Signal Strength', fontsize=12)
    ax_c.set_title('(C) Signal Strength Sensitivity (Video Streaming)', fontsize=13, fontweight='bold')
    ax_c.grid(axis='y', alpha=0.3)
    
    for bar, tte in zip(bars_sig, tte_by_signal):
        ax_c.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
                 f'{tte:.1f}h', ha='center', fontsize=10, fontweight='bold')
    
    # ----- (D) 屏幕亮度灵敏度 -----
    ax_d = axs[1, 1]
    brightness_levels = [0.2, 0.4, 0.6, 0.8, 1.0]
    brightness_labels = ['20%', '40%', '60%', '80%', '100%']
    tte_by_brightness = []
    
    for br in brightness_levels:
        tte_br, _ = run_simulation('Social_Browsing', override_params={'brightness': br})
        tte_by_brightness.append(tte_br)
    
    colors_br = plt.cm.YlOrRd(np.linspace(0.2, 0.9, len(brightness_levels)))
    bars_br = ax_d.bar(brightness_labels, tte_by_brightness, color=colors_br,
                       edgecolor='black', linewidth=0.8, width=0.6)
    ax_d.set_ylabel('Time-to-Empty (Hours)', fontsize=12)
    ax_d.set_xlabel('Screen Brightness Level', fontsize=12)
    ax_d.set_title('(D) Brightness Sensitivity (Social Browsing)', fontsize=13, fontweight='bold')
    ax_d.grid(axis='y', alpha=0.3)
    
    for bar, tte in zip(bars_br, tte_by_brightness):
        ax_d.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f'{tte:.1f}h', ha='center', fontsize=10, fontweight='bold')
    
    plt.suptitle('Time-to-Empty Predictions and Power Consumption Analysis', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Fig2_TTE_Drivers.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    gain_signal = (tte_by_signal[-1] - tte_by_signal[0]) / tte_by_signal[0] * 100
    gain_brightness = (tte_by_brightness[0] - tte_by_brightness[-1]) / tte_by_brightness[-1] * 100
    
    print(f"  → Fig2 saved: {len(all_scenarios)} scenarios analyzed")
    print(f"     TTEs: {[f'{t:.1f}h' for t in ttes]}")
    print(f"     Signal gain: +{gain_signal:.1f}%, Brightness gain: +{gain_brightness:.1f}%")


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
