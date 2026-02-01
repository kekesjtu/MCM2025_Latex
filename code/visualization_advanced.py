"""
visualization_advanced.py - 高级可视化模块
=============================================

本模块包含高级分析图表生成函数 (Fig5-9)：
- Fig5: 马尔可夫链仿真可视化
- Fig6: 蒙特卡洛续航分布
- Fig7: 转移矩阵分析
- Fig8: 用户画像对比
- Fig9: 蒙特卡洛用户对比

作者: MCM2026 Team
更新: 2026-01-31
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns
from simulation_core import (
    run_simulation_markov, run_monte_carlo_tte,
    run_simulation_with_custom_markov
)
from scenarios import SCENARIOS
from power_models import AdvancedPowerModel
from markov_models import MarkovScenarioModel
from power_generator import MarkovPowerGenerator

# ==========================================
# 配置
# ==========================================

plt.style.use('default')
sns.set_context("paper", font_scale=1.2)
sns.set_style("ticks")
OUTPUT_DIR = 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 场景颜色映射
SCENARIO_COLORS = {
    'Idle': '#90EE90', 
    'Reading_Dark': '#87CEEB', 
    'Social_Browsing': '#FFD700', 
    'Video_Streaming': '#FFA500',
    'Gaming_Heavy': '#FF4500', 
    'Navigation_Outdoor': '#9370DB',
    'Call_Active': '#FF69B4', 
    'Video_WeakSignal': '#DC143C'
}


# ==========================================
# Fig 5: 马尔可夫链仿真可视化
# ==========================================

def fig5_markov_simulation():
    """展示马尔可夫链驱动的动态场景切换仿真"""
    print("Generating Fig 5: Markov Chain Simulation...")
    
    tte, data, transitions = run_simulation_markov(
        t_env=298.15, soh=1.0, max_hours=24, 
        use_time_varying=True, seed=42, start_hour=8
    )
    
    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.8])
    
    t = data['time_h']
    
    # (A) SOC 曲线
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, np.array(data['soc']) * 100, 'b-', lw=2)
    ax1.set_ylabel('SOC (%)')
    ax1.set_title('(A) State of Charge with Dynamic Scenarios')
    ax1.grid(True, alpha=0.3)
    
    # (B) 功耗曲线 - 颜色编码场景
    ax2 = fig.add_subplot(gs[0, 1])
    for i in range(len(t) - 1):
        color = SCENARIO_COLORS.get(data['scenario'][i], 'gray')
        ax2.plot([t[i], t[i+1]], [data['power'][i], data['power'][i+1]], 
                color=color, lw=2)
    
    ax2.set_ylabel('Power (W)')
    ax2.set_title('(B) Power Consumption (Color = Scenario)')
    ax2.grid(True, alpha=0.3)
    
    # (C) 温度曲线
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(t, data['temp_c'], 'r-', lw=2)
    ax3.set_ylabel('Temperature (°C)')
    ax3.set_xlabel('Time (Hours)')
    ax3.set_title('(C) Battery Temperature')
    ax3.grid(True, alpha=0.3)
    
    # (D) 场景时间线
    ax4 = fig.add_subplot(gs[1, 1])
    for i in range(len(t) - 1):
        color = SCENARIO_COLORS.get(data['scenario'][i], 'gray')
        ax4.fill_between([t[i], t[i+1]], 0, 1, color=color, alpha=0.8)
    
    ax4.set_yticks([])
    ax4.set_xlabel('Time (Hours)')
    ax4.set_title('(D) Scenario Timeline (Markov State Transitions)')
    
    # 图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=c, label=s) 
        for s, c in SCENARIO_COLORS.items()
    ]
    ax4.legend(handles=legend_elements, loc='upper center', 
              bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=8)
    
    # (E) 场景分布
    ax5 = fig.add_subplot(gs[2, :])
    
    scenario_time = {}
    for s in data['scenario']:
        scenario_time[s] = scenario_time.get(s, 0) + 1
    
    total = sum(scenario_time.values())
    scenarios = list(scenario_time.keys())
    percentages = [scenario_time[s] / total * 100 for s in scenarios]
    colors = [SCENARIO_COLORS.get(s, 'gray') for s in scenarios]
    
    bars = ax5.barh(scenarios, percentages, color=colors)
    ax5.set_xlabel('Time Percentage (%)')
    ax5.set_title(
        f'(E) Scenario Distribution (TTE = {tte:.2f} hours, '
        f'{len(transitions)} transitions)'
    )
    
    for bar, pct in zip(bars, percentages):
        ax5.text(bar.get_width() + 0.5, 
                bar.get_y() + bar.get_height()/2,
                f'{pct:.1f}%', va='center', fontsize=9)
    
    plt.suptitle(
        'Markov Chain-Driven Battery Simulation', 
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Fig5_Markov_Simulation.png", dpi=300)
    plt.close()
    
    print(f"  → Fig5: TTE={tte:.2f}h, {len(transitions)} transitions")


# ==========================================
# Fig 6: 蒙特卡洛续航分布
# ==========================================

def fig6_monte_carlo_tte(n_samples=50):
    """蒙特卡洛仿真：续航时间的概率分布"""
    print(f"Generating Fig 6: Monte Carlo TTE (n={n_samples})...")
    
    tte_samples, stats = run_monte_carlo_tte(n_samples=n_samples)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # (A) 直方图 + KDE
    ax1.hist(tte_samples, bins=15, density=True, alpha=0.7, 
            color='steelblue', edgecolor='white', label='Samples')
    
    # KDE
    from scipy import stats as sp_stats
    kde = sp_stats.gaussian_kde(tte_samples)
    x_range = np.linspace(
        tte_samples.min() - 0.5, 
        tte_samples.max() + 0.5, 
        100
    )
    ax1.plot(x_range, kde(x_range), 'r-', lw=2, label='KDE')
    
    # 标记统计量
    ax1.axvline(stats['mean'], color='green', linestyle='--', lw=2, 
               label=f"Mean: {stats['mean']:.2f}h")
    ax1.axvline(stats['percentile_5'], color='orange', linestyle=':', lw=2,
               label=f"5%: {stats['percentile_5']:.2f}h")
    ax1.axvline(stats['percentile_95'], color='orange', linestyle=':', lw=2,
               label=f"95%: {stats['percentile_95']:.2f}h")
    
    ax1.set_xlabel('Time-to-Empty (Hours)')
    ax1.set_ylabel('Probability Density')
    ax1.set_title(f'(A) TTE Distribution (n={n_samples} samples)')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # (B) 箱线图 + 稳态估计
    gen = MarkovPowerGenerator(use_time_varying=False)
    expected_power, _, _ = gen.get_expected_power_profile()
    
    battery_wh = 15.0
    steady_state_tte = battery_wh / expected_power
    
    ax2.boxplot(tte_samples, vert=True, widths=0.5)
    ax2.axhline(steady_state_tte, color='red', linestyle='--', lw=2,
               label=f'Steady-State: {steady_state_tte:.2f}h')
    ax2.axhline(stats['mean'], color='green', linestyle='-', lw=2,
               label=f'MC Mean: {stats["mean"]:.2f}h')
    
    ax2.set_ylabel('Time-to-Empty (Hours)')
    ax2.set_title('(B) TTE Box Plot vs Steady-State')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 统计信息文本框
    textstr = (
        f"Statistics:\n"
        f"Mean: {stats['mean']:.2f}h\n"
        f"Std: {stats['std']:.2f}h\n"
        f"Median: {stats['median']:.2f}h\n"
        f"Range: [{stats['min']:.2f}, {stats['max']:.2f}]h\n"
        f"90% CI: [{stats['percentile_5']:.2f}, "
        f"{stats['percentile_95']:.2f}]h"
    )
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax2.text(1.35, 0.5, textstr, transform=ax2.transAxes, 
            fontsize=10, verticalalignment='center', bbox=props)
    
    plt.suptitle(
        'Monte Carlo Analysis of Battery Life Uncertainty', 
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Fig6_Monte_Carlo_TTE.png", dpi=300)
    plt.close()
    
    print(f"  → Fig6: Mean={stats['mean']:.2f}h, Std={stats['std']:.2f}h")


# ==========================================
# Fig 7: 转移矩阵分析
# ==========================================

def fig7_transition_matrix_analysis():
    """可视化转移概率矩阵热力图（单独一张图）"""
    print("Generating Fig 7: Transition Matrix Heatmap...")
    
    markov = MarkovScenarioModel()
    
    # 单独一张热力图
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 转移概率矩阵热力图
    im = ax.imshow(markov.P, cmap='YlOrRd', vmin=0, vmax=0.5)
    ax.set_xticks(range(len(markov.states)))
    ax.set_yticks(range(len(markov.states)))
    ax.set_xticklabels(
        [s[:8] for s in markov.states], 
        rotation=45, ha='right', fontsize=10
    )
    ax.set_yticklabels([s[:8] for s in markov.states], fontsize=10)
    ax.set_xlabel('To State', fontsize=12)
    ax.set_ylabel('From State', fontsize=12)
    ax.set_title('Transition Probability Matrix $\\mathbf{P}$', fontsize=14, fontweight='bold')
    
    # 添加数值标注
    for i in range(len(markov.states)):
        for j in range(len(markov.states)):
            color = 'white' if markov.P[i, j] > 0.25 else 'black'
            ax.text(j, i, f'{markov.P[i, j]:.2f}',
                    ha='center', va='center', fontsize=8, color=color)
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Transition Probability', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Fig7_Transition_Matrix.png", dpi=300)
    plt.close()
    
    print("  → Fig7: Transition matrix heatmap saved")


# ==========================================
# Fig 8: 用户画像对比
# ==========================================

def fig8_user_profile_comparison():
    """对比重度用户和轻度用户的电池消耗模式（生成组合图）"""
    print("Generating Fig 8: User Profile Comparison...")
    
    # 获取用户配置
    heavy_matrix = MarkovScenarioModel.get_heavy_user_matrix()
    heavy_durations = MarkovScenarioModel.get_heavy_user_durations()
    light_matrix = MarkovScenarioModel.get_light_user_matrix()
    light_durations = MarkovScenarioModel.get_light_user_durations()
    
    # 运行仿真 (固定种子以确保可复现的典型行为样例)
    print("  → Simulating Heavy User...")
    tte_heavy, data_heavy, trans_heavy = run_simulation_with_custom_markov(
        heavy_matrix, heavy_durations, max_hours=24, seed=43
    )
    
    print("  → Simulating Light User...")
    tte_light, data_light, trans_light = run_simulation_with_custom_markov(
        light_matrix, light_durations, max_hours=24, seed=43
    )
    
    avg_power_heavy = np.mean(data_heavy['power'])
    avg_power_light = np.mean(data_light['power'])
    
    # ===== 组合图: User_Profile.png =====
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('User Behavior Profile Comparison', fontsize=14, fontweight='bold')
    
    # (A) SOC 对比图
    ax1.plot(
        data_heavy['time_h'], 
        np.array(data_heavy['soc']) * 100, 
        'r-', lw=2.5, label=f'Heavy User (TTE={tte_heavy:.1f}h)'
    )
    ax1.plot(
        data_light['time_h'], 
        np.array(data_light['soc']) * 100, 
        'b-', lw=2.5, label=f'Light User (TTE={tte_light:.1f}h)'
    )
    ax1.axhline(20, color='gray', linestyle='--', 
                alpha=0.5, label='Low Battery (20%)')
    ax1.set_xlabel('Time (Hours)', fontsize=12)
    ax1.set_ylabel('SOC (%)', fontsize=12)
    ax1.set_title('(A) SOC Comparison: Heavy vs Light Users', fontsize=12)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, max(data_heavy['time_h'][-1], data_light['time_h'][-1]) * 1.05)
    ax1.set_ylim(0, 105)
    
    # (B) 功耗对比图 - Y轴固定0-7W以显示完整功耗范围
    ax2.step(data_heavy['time_h'], data_heavy['power'], 
             'r-', lw=1.5, alpha=0.8, where='post', label='Heavy User')
    ax2.axhline(avg_power_heavy, color='red', linestyle='--', lw=2,
                label=f'Avg: {avg_power_heavy:.2f}W')
    
    ax2.step(data_light['time_h'], data_light['power'], 
             'b-', lw=1.5, alpha=0.8, where='post', label='Light User')
    ax2.axhline(avg_power_light, color='blue', linestyle='--', lw=2,
                label=f'Avg: {avg_power_light:.2f}W')
    
    ax2.set_xlabel('Time (Hours)', fontsize=12)
    ax2.set_ylabel('Power (W)', fontsize=12)
    ax2.set_title('(B) Power Consumption Comparison', fontsize=12)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, max(data_heavy['time_h'][-1], data_light['time_h'][-1]) * 1.05)
    # 固定Y轴范围为0-7W，确保能显示高功耗场景(如Gaming可达6W)
    ax2.set_ylim(0, 7)
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/User_Profile.png", dpi=300)
    plt.close()
    
    print(f"  → Fig8: User_Profile.png saved")
    print(f"  → Heavy={tte_heavy:.1f}h (Avg Power: {avg_power_heavy:.2f}W)")
    print(f"  → Light={tte_light:.1f}h (Avg Power: {avg_power_light:.2f}W)")


# ==========================================
# Fig 9: 蒙特卡洛用户对比
# ==========================================

def fig9_monte_carlo_comparison(n_samples=30):
    """蒙特卡洛对比：两种用户画像的续航分布"""
    print(f"Generating Fig 9: MC User Comparison (n={n_samples})...")
    
    heavy_matrix = MarkovScenarioModel.get_heavy_user_matrix()
    heavy_durations = MarkovScenarioModel.get_heavy_user_durations()
    light_matrix = MarkovScenarioModel.get_light_user_matrix()
    light_durations = MarkovScenarioModel.get_light_user_durations()
    
    tte_heavy_samples = []
    tte_light_samples = []
    
    for i in range(n_samples):
        tte_h, _, _ = run_simulation_with_custom_markov(
            heavy_matrix, heavy_durations, max_hours=24, seed=i
        )
        tte_l, _, _ = run_simulation_with_custom_markov(
            light_matrix, light_durations, max_hours=24, seed=i
        )
        tte_heavy_samples.append(tte_h)
        tte_light_samples.append(tte_l)
        
        if (i + 1) % 10 == 0:
            print(f"  → Progress: {i+1}/{n_samples}")
    
    tte_heavy_samples = np.array(tte_heavy_samples)
    tte_light_samples = np.array(tte_light_samples)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # (A) 直方图对比
    bins = np.linspace(
        min(tte_heavy_samples.min(), tte_light_samples.min()) - 0.5,
        max(tte_heavy_samples.max(), tte_light_samples.max()) + 0.5,
        20
    )
    
    ax1.hist(tte_heavy_samples, bins=bins, alpha=0.6, color='#FF6B6B', 
            label=f'Heavy (μ={np.mean(tte_heavy_samples):.1f}h, '
                  f'σ={np.std(tte_heavy_samples):.2f}h)',
            edgecolor='white')
    ax1.hist(tte_light_samples, bins=bins, alpha=0.6, color='#4ECDC4',
            label=f'Light (μ={np.mean(tte_light_samples):.1f}h, '
                  f'σ={np.std(tte_light_samples):.2f}h)',
            edgecolor='white')
    
    ax1.axvline(np.mean(tte_heavy_samples), 
               color='red', linestyle='--', lw=2)
    ax1.axvline(np.mean(tte_light_samples), 
               color='teal', linestyle='--', lw=2)
    
    ax1.set_xlabel('Time-to-Empty (Hours)')
    ax1.set_ylabel('Frequency')
    ax1.set_title(f'(A) TTE Distribution (n={n_samples})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # (B) 箱线图对比
    bp = ax2.boxplot([tte_heavy_samples, tte_light_samples], 
                     labels=['Heavy User', 'Light User'],
                     patch_artist=True)
    bp['boxes'][0].set_facecolor('#FF6B6B')
    bp['boxes'][1].set_facecolor('#4ECDC4')
    
    ax2.set_ylabel('Time-to-Empty (Hours)')
    ax2.set_title('(B) TTE Box Plot Comparison')
    ax2.grid(axis='y', alpha=0.3)
    
    plt.suptitle(
        'Monte Carlo Analysis: User Profile Impact', 
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Fig9_MC_Comparison.png", dpi=300)
    plt.close()
    
    print(f"  → Fig9: Heavy={np.mean(tte_heavy_samples):.1f}h, "
          f"Light={np.mean(tte_light_samples):.1f}h")


# ==========================================
# 批量生成
# ==========================================

def generate_all_advanced_figures():
    """生成所有高级图表"""
    print("=== Generating Advanced Figures (5-9) ===\n")
    fig5_markov_simulation()
    fig6_monte_carlo_tte(n_samples=50)
    fig7_transition_matrix_analysis()
    fig8_user_profile_comparison()
    fig9_monte_carlo_comparison(n_samples=30)
    print("\n✓ Advanced figures complete")


if __name__ == "__main__":
    generate_all_advanced_figures()
