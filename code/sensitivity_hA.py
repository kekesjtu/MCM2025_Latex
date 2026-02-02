"""
sensitivity_hA.py - 散热系数 hA 灵敏度分析模块
=============================================

本模块用于分析散热性能 (hA) 对电池耗尽时间 (Time-to-Empty) 的影响。

hA 参数说明:
-----------
hA (W/K) 是热模型中的等效散热系数，表示电池与环境之间的热传导能力。
- 较大的 hA 值意味着更好的散热，电池温度更接近环境温度
- 较小的 hA 值意味着较差的散热，高负载下电池容易过热

物理意义:
---------
- hA = 0.02 W/K: 散热较差 (如手机壳包裹紧密)
- hA = 0.05 W/K: 典型值 (正常使用)
- hA = 0.10 W/K: 散热良好 (金属外壳、主动散热)
- hA = 0.20 W/K: 散热优秀 (带风扇散热)

作者: MCM2026 Team
更新: 2026-02-01
"""

import numpy as np
import matplotlib.pyplot as plt
from battery_physics import LiIonBattery
from scenarios import SCENARIOS
from power_models import get_dynamic_power

# ==========================================
# 核心仿真函数 (支持自定义 hA)
# ==========================================

def run_simulation_with_hA(scenario_name, hA_value, t_env=298.15, soh=1.0, max_hours=24):
    """
    运行单次完整仿真，使用指定的 hA 值
    
    Parameters:
    -----------
    scenario_name : str
        场景名称 (来自 SCENARIOS)
    hA_value : float
        散热系数 (W/K)
    t_env : float
        环境温度 (K)
    soh : float
        初始健康度 [0,1]
    max_hours : float
        最大仿真时长 (小时)
        
    Returns:
    --------
    tte : float
        续航时间 (小时)
    history : dict
        时序数据字典
    """
    # 创建电池实例，使用自定义 hA 值
    battery = LiIonBattery(T_env=t_env, hA=hA_value)
    state = np.array([1.0, t_env, soh])
    
    dt = 1.0  # 1秒精度
    curr_time = 0
    max_time = max_hours * 3600
    
    history = {
        'time_h': [], 'soc': [], 'voltage': [], 
        'temp_c': [], 'power': [], 'current': []
    }
    
    while curr_time < max_time:
        # 获取当前功率
        P_load = get_dynamic_power(curr_time, state, scenario_name)
        
        # 计算电池状态
        soc, T_bat, soh_now = state
        R_now = battery.get_internal_resistance(soc, T_bat)
        V_oc = battery.get_ocv(soc)
        
        # 计算电流
        delta = V_oc**2 - 4 * R_now * P_load
        if delta < 0:
            break
            
        I_now = (V_oc - np.sqrt(delta)) / (2 * R_now)
        V_term = V_oc - I_now * R_now
        
        if V_term < battery.V_cutoff:
            break
        
        # 记录数据 (每 60s)
        if curr_time % 60 == 0:
            history['time_h'].append(curr_time / 3600.0)
            history['soc'].append(soc)
            history['voltage'].append(V_term)
            history['temp_c'].append(T_bat - 273.15)
            history['power'].append(P_load)
            history['current'].append(I_now)
        
        # RK4 积分 (简化版)
        derivs, _, _, success = battery.compute_derivatives(curr_time, state, P_load)
        if not success:
            break
            
        state = state + derivs * dt
        
        if state[0] <= 0.0:
            break
            
        curr_time += dt
        
    return curr_time / 3600.0, history


# ==========================================
# hA 灵敏度扫描
# ==========================================

def scan_hA_sensitivity(scenario_name='Gaming_Heavy', 
                        hA_range=None,
                        t_env=298.15,
                        n_points=20):
    """
    扫描 hA 参数，分析其对续航时间的影响
    
    Parameters:
    -----------
    scenario_name : str
        场景名称
    hA_range : tuple
        hA 扫描范围 (min, max)，默认 (0.01, 0.30) W/K
    t_env : float
        环境温度 (K)
    n_points : int
        扫描点数
        
    Returns:
    --------
    results : dict
        包含 hA 值、TTE、峰值温度等数据
    """
    if hA_range is None:
        hA_range = (0.01, 0.30)
    
    hA_values = np.linspace(hA_range[0], hA_range[1], n_points)
    
    tte_values = []
    peak_temp_values = []
    avg_temp_values = []
    
    print(f"===== hA 灵敏度分析 =====")
    print(f"场景: {scenario_name}")
    print(f"环境温度: {t_env - 273.15:.1f}°C")
    print(f"扫描范围: {hA_range[0]:.3f} - {hA_range[1]:.3f} W/K")
    print(f"扫描点数: {n_points}")
    print("-" * 40)
    
    for i, hA in enumerate(hA_values):
        tte, history = run_simulation_with_hA(
            scenario_name=scenario_name,
            hA_value=hA,
            t_env=t_env
        )
        
        tte_values.append(tte)
        
        if len(history['temp_c']) > 0:
            peak_temp_values.append(max(history['temp_c']))
            avg_temp_values.append(np.mean(history['temp_c']))
        else:
            peak_temp_values.append(np.nan)
            avg_temp_values.append(np.nan)
        
        print(f"  [{i+1:2d}/{n_points}] hA={hA:.4f} W/K -> TTE={tte:.2f}h, T_peak={peak_temp_values[-1]:.1f}°C")
    
    results = {
        'hA_values': hA_values,
        'tte_values': np.array(tte_values),
        'peak_temp': np.array(peak_temp_values),
        'avg_temp': np.array(avg_temp_values),
        'scenario': scenario_name,
        't_env': t_env
    }
    
    return results


# ==========================================
# 可视化函数
# ==========================================

def plot_hA_sensitivity(results, save_path=None):
    """
    绘制 hA 灵敏度分析结果
    
    Parameters:
    -----------
    results : dict
        scan_hA_sensitivity 返回的结果
    save_path : str, optional
        保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    hA = results['hA_values']
    tte = results['tte_values']
    peak_temp = results['peak_temp']
    
    # 左图: TTE vs hA
    ax1 = axes[0]
    ax1.plot(hA, tte, 'o-', color='#2E86AB', linewidth=2, markersize=6)
    ax1.set_xlabel('Heat Transfer Coefficient hA (W/K)', fontsize=12)
    ax1.set_ylabel('Time-to-Empty (Hours)', fontsize=12)
    ax1.set_title(f'Sensitivity: hA vs Battery Life\n(Scenario: {results["scenario"]})', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([min(hA), max(hA)])
    
    # 添加参考线
    baseline_hA = 0.05
    if baseline_hA >= min(hA) and baseline_hA <= max(hA):
        # 插值获取 baseline TTE
        baseline_tte = np.interp(baseline_hA, hA, tte)
        ax1.axvline(x=baseline_hA, color='red', linestyle='--', alpha=0.7, label=f'Baseline (hA={baseline_hA})')
        ax1.axhline(y=baseline_tte, color='red', linestyle='--', alpha=0.3)
        ax1.legend()
    
    # 右图: Peak Temperature vs hA
    ax2 = axes[1]
    ax2.plot(hA, peak_temp, 's-', color='#E94F37', linewidth=2, markersize=6)
    ax2.set_xlabel('Heat Transfer Coefficient hA (W/K)', fontsize=12)
    ax2.set_ylabel('Peak Temperature (°C)', fontsize=12)
    ax2.set_title('Peak Battery Temperature vs Heat Dissipation', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([min(hA), max(hA)])
    
    # 添加热节流阈值线
    throttle_temp = 45
    ax2.axhline(y=throttle_temp, color='orange', linestyle='--', alpha=0.7, 
                label=f'Thermal Throttling Threshold ({throttle_temp}°C)')
    ax2.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n图像已保存至: {save_path}")
    
    plt.show()
    
    return fig


def plot_hA_comparison(scenario_list=None, hA_range=(0.01, 0.20), n_points=15, save_path=None):
    """
    多场景 hA 灵敏度对比
    
    Parameters:
    -----------
    scenario_list : list
        场景列表
    hA_range : tuple
        hA 扫描范围
    n_points : int
        扫描点数
    save_path : str, optional
        保存路径
    """
    if scenario_list is None:
        scenario_list = ['Idle', 'Video_Streaming', 'Gaming_Heavy']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['#4CAF50', '#2196F3', '#E91E63', '#FF9800', '#9C27B0']
    
    for i, scenario in enumerate(scenario_list):
        print(f"\n=== 处理场景: {scenario} ===")
        results = scan_hA_sensitivity(
            scenario_name=scenario,
            hA_range=hA_range,
            n_points=n_points
        )
        
        color = colors[i % len(colors)]
        ax.plot(results['hA_values'], results['tte_values'], 
                'o-', color=color, linewidth=2, markersize=5, 
                label=scenario)
    
    ax.set_xlabel('Heat Transfer Coefficient hA (W/K)', fontsize=12)
    ax.set_ylabel('Time-to-Empty (Hours)', fontsize=12)
    ax.set_title('Heat Dissipation Sensitivity Across Usage Scenarios', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    # 添加 baseline 参考线
    ax.axvline(x=0.05, color='gray', linestyle='--', alpha=0.5, label='_nolegend_')
    ax.text(0.052, ax.get_ylim()[1]*0.95, 'Typical Value', fontsize=9, color='gray')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n图像已保存至: {save_path}")
    
    plt.show()
    
    return fig


# ==========================================
# 主函数
# ==========================================

def main():
    """
    主函数：执行 hA 灵敏度分析并生成图表
    """
    print("=" * 50)
    print("散热系数 (hA) 对电池续航时间的灵敏度分析")
    print("=" * 50)
    
    # 1. 单场景详细分析 (Gaming_Heavy)
    print("\n[1] 单场景分析: Gaming_Heavy")
    results_gaming = scan_hA_sensitivity(
        scenario_name='Gaming_Heavy',
        hA_range=(0.01, 0.25),
        n_points=20
    )
    
    # 计算灵敏度指标
    hA_baseline = 0.05
    idx_baseline = np.argmin(np.abs(results_gaming['hA_values'] - hA_baseline))
    tte_baseline = results_gaming['tte_values'][idx_baseline]
    
    # 计算 hA 变化 ±50% 时的 TTE 变化
    hA_low = hA_baseline * 0.5
    hA_high = hA_baseline * 1.5
    tte_low = np.interp(hA_low, results_gaming['hA_values'], results_gaming['tte_values'])
    tte_high = np.interp(hA_high, results_gaming['hA_values'], results_gaming['tte_values'])
    
    print("\n===== 灵敏度统计 =====")
    print(f"基准 hA = {hA_baseline:.3f} W/K")
    print(f"基准 TTE = {tte_baseline:.2f} h")
    print(f"hA 降低 50% ({hA_low:.3f} W/K): TTE = {tte_low:.2f} h ({(tte_low/tte_baseline - 1)*100:+.1f}%)")
    print(f"hA 增加 50% ({hA_high:.3f} W/K): TTE = {tte_high:.2f} h ({(tte_high/tte_baseline - 1)*100:+.1f}%)")
    
    # 绘制单场景结果
    plot_hA_sensitivity(results_gaming, save_path='./output/Sensitivity_hA_Gaming.png')
    
    # 2. 多场景对比
    print("\n[2] 多场景对比分析")
    plot_hA_comparison(
        scenario_list=['Idle', 'Video_Streaming', 'Gaming_Heavy'],
        hA_range=(0.01, 0.20),
        n_points=15,
        save_path='./output/Sensitivity_hA_Comparison.png'
    )
    
    print("\n===== 分析完成 =====")


if __name__ == "__main__":
    main()
