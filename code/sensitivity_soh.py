"""
sensitivity_soh.py - 初始SOH对电池续航时间的灵敏度分析
=============================================

本模块用于分析初始健康状态 (SOH) 对电池耗尽时间 (Time-to-Empty) 的影响。

SOH 参数说明:
-----------
SOH (State of Health) 表示电池的健康状态，取值范围 [0, 1]
- SOH = 1.0: 全新电池，容量 100%
- SOH = 0.8: 老化电池，容量 80%，通常被认为是电池寿命终点
- SOH = 0.5: 严重老化，容量仅 50%

影响机制:
---------
1. 容量衰减: 有效容量 Q_eff = Q_nom * SOH * η(T)
2. 内阻增加: 老化电池内阻更高，导致效率下降
3. TTE 下降: 低 SOH 导致可用能量减少和效率下降的双重影响

作者: MCM2026 Team
更新: 2026-02-02
"""

import numpy as np
import matplotlib.pyplot as plt
from battery_physics import LiIonBattery
from scenarios import SCENARIOS
from power_models import get_dynamic_power
import os

# 确保输出目录存在
OUTPUT_DIR = 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs('../figures', exist_ok=True)


def run_simulation_with_soh(scenario_name, soh_value, t_env=298.15, max_hours=24):
    """
    运行单次完整仿真，使用指定的初始 SOH 值
    
    Parameters:
    -----------
    scenario_name : str
        场景名称 (来自 SCENARIOS)
    soh_value : float
        初始健康度 [0,1]
    t_env : float
        环境温度 (K)
    max_hours : float
        最大仿真时长 (小时)
        
    Returns:
    --------
    tte : float
        续航时间 (小时)
    """
    battery = LiIonBattery(T_env=t_env)
    state = np.array([1.0, t_env, soh_value])  # [SOC=100%, T_env, SOH]
    
    dt = 1.0  # 1秒精度
    curr_time = 0
    max_time = max_hours * 3600
    
    while curr_time < max_time:
        # 获取当前功率
        P_load = get_dynamic_power(curr_time, state, scenario_name)
        
        # 计算电池状态
        derivs, I, V_term, success = battery.compute_derivatives(curr_time, state, P_load)
        
        if not success or V_term < battery.V_cutoff:
            break
        
        state = state + derivs * dt
        
        if state[0] <= 0.0:
            break
            
        curr_time += dt
        
    return curr_time / 3600.0


def scan_soh_sensitivity(scenario_name='Gaming_Heavy', 
                         soh_range=(0.5, 1.0),
                         t_env=298.15,
                         n_points=11):
    """
    扫描 SOH 参数，分析其对续航时间的影响
    
    Parameters:
    -----------
    scenario_name : str
        场景名称
    soh_range : tuple
        SOH 扫描范围 (min, max)
    t_env : float
        环境温度 (K)
    n_points : int
        扫描点数
        
    Returns:
    --------
    results : dict
        包含 SOH 值、TTE 等数据
    """
    soh_values = np.linspace(soh_range[0], soh_range[1], n_points)
    tte_values = []
    
    print(f"===== SOH 灵敏度分析 =====")
    print(f"场景: {scenario_name}")
    print(f"环境温度: {t_env - 273.15:.1f}°C")
    print(f"SOH 扫描范围: {soh_range[0]*100:.0f}% - {soh_range[1]*100:.0f}%")
    print("-" * 40)
    
    for i, soh in enumerate(soh_values):
        tte = run_simulation_with_soh(
            scenario_name=scenario_name,
            soh_value=soh,
            t_env=t_env
        )
        tte_values.append(tte)
        print(f"  [{i+1:2d}/{n_points}] SOH={soh*100:.0f}% -> TTE={tte:.2f}h")
    
    results = {
        'soh_values': soh_values,
        'tte_values': np.array(tte_values),
        'scenario': scenario_name,
        't_env': t_env
    }
    
    return results


def analyze_soh_multi_scenario():
    """
    多场景SOH敏感性分析，生成对比图
    """
    print("=" * 50)
    print("初始 SOH 对电池续航时间的灵敏度分析")
    print("=" * 50)
    
    # 分析场景
    scenarios = ['Gaming_Heavy', 'Social_Browsing', 'Reading_Dark']
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    labels = ['Gaming', 'Social Browsing', 'Reading']
    
    soh_range = (0.5, 1.0)
    n_points = 11
    
    plt.figure(figsize=(10, 6))
    
    all_results = []
    for i, scenario in enumerate(scenarios):
        print(f"\n=== 场景: {scenario} ===")
        results = scan_soh_sensitivity(
            scenario_name=scenario,
            soh_range=soh_range,
            n_points=n_points
        )
        all_results.append(results)
        
        # 绘制曲线
        plt.plot(results['soh_values'] * 100, results['tte_values'], 
                 'o-', color=colors[i], linewidth=2.5, markersize=7, 
                 label=labels[i])
    
    # 图形美化
    plt.xlabel('Initial State of Health (%)', fontsize=12)
    plt.ylabel('Time-to-Empty (Hours)', fontsize=12)
    plt.title('Sensitivity: Initial SOH vs Battery Life', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(loc='upper left', fontsize=11)
    
    # 添加参考线
    plt.axvline(x=80, color='gray', linestyle='--', alpha=0.6)
    plt.text(81, plt.ylim()[0] + 0.5, 'EOL (80%)', fontsize=9, color='gray')
    
    plt.xlim([48, 102])
    plt.tight_layout()
    
    # 保存图像
    save_path = f'{OUTPUT_DIR}/Analysis_SOH_Sensitivity.png'
    plt.savefig(save_path, dpi=300)
    plt.savefig('../figures/Analysis_SOH_Sensitivity.png', dpi=300)
    print(f"\n图像已保存至: {save_path} 和 figures/Analysis_SOH_Sensitivity.png")
    
    # 计算并打印统计数据
    print("\n===== 统计摘要 =====")
    for i, scenario in enumerate(scenarios):
        results = all_results[i]
        tte_100 = results['tte_values'][-1]  # SOH=100%
        tte_80 = np.interp(0.8, results['soh_values'], results['tte_values'])
        tte_50 = results['tte_values'][0]  # SOH=50%
        
        reduction_80 = (1 - tte_80/tte_100) * 100
        reduction_50 = (1 - tte_50/tte_100) * 100
        
        print(f"\n{labels[i]}:")
        print(f"  SOH=100%: TTE={tte_100:.2f}h (baseline)")
        print(f"  SOH=80%:  TTE={tte_80:.2f}h (-{reduction_80:.1f}%)")
        print(f"  SOH=50%:  TTE={tte_50:.2f}h (-{reduction_50:.1f}%)")
    
    plt.show()
    return all_results


if __name__ == "__main__":
    analyze_soh_multi_scenario()
