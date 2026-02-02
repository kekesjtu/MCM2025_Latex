"""
analysis_dynamic_vs_constant.py - 动态负载 vs 恒定负载对比分析
=====================================================================

本模块对比分析两种功率模式对电池耗尽时间(TTE)的影响：
1. 动态负载：基于马尔可夫链的用户行为模式切换（功率随时间波动）
2. 恒定负载：使用动态负载的时间平均功率作为恒定功率

分析目的：
---------
说明即使平均功率相同，由于非线性效应的存在，两种负载模式的
电池耗尽时间也可能不同。

非线性效应来源：
1. 热效应：高功率阶段温度升高 → 内阻增大 + 漏电增加
2. 内阻-SOC依赖：电流波动导致 I²R 损耗的非线性累积
3. 热节流：高温时系统降频，影响功率需求

作者: MCM2026 Team
更新: 2026-02-01
"""

import numpy as np
import matplotlib.pyplot as plt
from battery_physics import LiIonBattery
from simulation_core import run_simulation_markov
from scenarios import SCENARIOS
from power_models import AdvancedPowerModel

# ==========================================
# 恒定功率仿真
# ==========================================

def run_simulation_constant_power(P_constant, t_env=298.15, soh=1.0, max_hours=24):
    """
    使用恒定功率运行电池仿真
    
    Parameters:
    -----------
    P_constant : float
        恒定功率 (W)
    t_env : float
        环境温度 (K)
    soh : float
        初始健康度
    max_hours : float
        最大仿真时长
        
    Returns:
    --------
    tte : float
        续航时间 (小时)
    history : dict
        时序数据
    """
    battery = LiIonBattery(T_env=t_env)
    state = np.array([1.0, t_env, soh])
    
    dt = 1.0  # 1秒精度
    curr_time = 0
    max_time = max_hours * 3600
    
    history = {
        'time_h': [], 'soc': [], 'voltage': [], 
        'temp_c': [], 'power': [], 'current': []
    }
    
    while curr_time < max_time:
        P_load = P_constant
        
        soc, T_bat, soh_now = state
        
        # 计算导数并积分
        derivs, I_now, V_term, success = battery.compute_derivatives(
            curr_time, state, P_load
        )
        
        if not success:
            break
            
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
        
        state = state + derivs * dt
        
        if state[0] <= 0.0:
            break
            
        curr_time += dt
        
    return curr_time / 3600.0, history


# ==========================================
# 动态负载仿真 (扩展版本，返回平均功率)
# ==========================================

def run_simulation_dynamic_with_avg_power(t_env=298.15, soh=1.0, max_hours=24, seed=43,
                                           user_type='heavy'):
    """
    运行动态负载仿真，并计算平均功率
    
    Parameters:
    -----------
    user_type : str
        用户类型: 'default', 'heavy', 'light'
        默认使用 'heavy' (重度用户)
    
    Returns:
    --------
    tte : float
        续航时间 (小时)
    history : dict
        时序数据
    avg_power : float
        时间加权平均功率 (W)
    transitions : list
        状态转换记录
    """
    tte, history, transitions = run_simulation_markov(
        t_env=t_env, soh=soh, max_hours=max_hours,
        use_time_varying=True, seed=seed, user_type=user_type
    )
    
    # 计算时间加权平均功率
    if len(history['power']) > 1:
        # 使用梯形积分
        times = np.array(history['time_h'])
        powers = np.array(history['power'])
        total_energy = np.trapz(powers, times)  # Wh
        total_time = times[-1] - times[0]  # h
        avg_power = total_energy / total_time if total_time > 0 else np.mean(powers)
    else:
        avg_power = history['power'][0] if history['power'] else 2.0
    
    return tte, history, avg_power, transitions


# ==========================================
# 对比分析
# ==========================================

def compare_dynamic_vs_constant(n_trials=5, t_env=298.15, max_hours=24):
    """
    进行动态负载 vs 恒定负载的对比分析
    
    改进说明:
    ---------
    1. 先运行所有动态负载仿真，计算总体平均功率
    2. 用这个统一的平均功率运行一次恒定负载仿真
    3. 这样恒定负载只有一个确定的 TTE 值，更能说明对比效果
    
    Parameters:
    -----------
    n_trials : int
        马尔可夫仿真的重复次数（用于统计）
    t_env : float
        环境温度 (K)
    max_hours : float
        最大仿真时长
        
    Returns:
    --------
    results : dict
        对比结果
    """
    print("=" * 60)
    print("动态负载 vs 恒定负载 对比分析")
    print("=" * 60)
    print(f"环境温度: {t_env - 273.15:.1f}°C")
    print(f"仿真次数: {n_trials}")
    print("-" * 60)
    
    dynamic_ttes = []
    dynamic_avg_powers = []
    dynamic_histories = []
    
    # ===== 第一阶段：运行所有动态负载仿真 =====
    print("\n[阶段1] 运行动态负载仿真...")
    for i in range(n_trials):
        seed = i + 12
        
        tte_dyn, hist_dyn, avg_pow, _ = run_simulation_dynamic_with_avg_power(
            t_env=t_env, max_hours=max_hours, seed=seed
        )
        dynamic_ttes.append(tte_dyn)
        dynamic_avg_powers.append(avg_pow)
        dynamic_histories.append(hist_dyn)
        
        print(f"  Trial {i+1}: TTE={tte_dyn:.2f}h, 平均功率={avg_pow:.2f}W")
    
    # 计算总体平均功率
    global_avg_power = np.mean(dynamic_avg_powers)
    print(f"\n总体平均功率: {global_avg_power:.2f} W")
    
    # 选择最具代表性的样本：平均功率最接近总体平均功率的那次仿真
    power_diffs = [abs(p - global_avg_power) for p in dynamic_avg_powers]
    representative_idx = np.argmin(power_diffs)
    print(f"代表性样本: Trial {representative_idx + 1} (功率={dynamic_avg_powers[representative_idx]:.2f}W)")
    
    # ===== 第二阶段：使用统一平均功率运行恒定负载仿真 =====
    print("\n[阶段2] 运行恒定负载仿真 (使用统一平均功率)...")
    tte_const, hist_const = run_simulation_constant_power(
        P_constant=global_avg_power, t_env=t_env, max_hours=max_hours
    )
    print(f"  恒定负载 TTE={tte_const:.2f}h (功率={global_avg_power:.2f}W)")
    
    # 统计分析
    # 使用调和平均计算 TTE 均值（调和平均更适合速率类数据）
    # 调和平均: H = n / sum(1/x_i)
    dyn_harmonic_mean = len(dynamic_ttes) / np.sum(1.0 / np.array(dynamic_ttes))
    dyn_arithmetic_mean = np.mean(dynamic_ttes)
    dyn_std = np.std(dynamic_ttes)
    
    # 计算每次动态仿真与恒定负载的差异
    tte_diffs = [(tte - tte_const) / tte_const * 100 for tte in dynamic_ttes]
    
    results = {
        'dynamic_ttes': np.array(dynamic_ttes),
        'dynamic_avg_powers': np.array(dynamic_avg_powers),
        'constant_tte': tte_const,  # 单一值
        'constant_ttes': np.array([tte_const]),  # 保持兼容性
        'sample_dynamic_history': dynamic_histories[representative_idx],  # 使用代表性样本
        'sample_dynamic_tte': dynamic_ttes[representative_idx],
        'sample_dynamic_power': dynamic_avg_powers[representative_idx],
        'sample_constant_history': hist_const,
        'sample_avg_power': global_avg_power,
        'global_avg_power': global_avg_power,
        't_env': t_env
    }
    
    tte_diff_pct = (dyn_harmonic_mean / tte_const - 1) * 100
    
    print("\n" + "=" * 60)
    print("统计结果")
    print("=" * 60)
    print(f"统一平均功率: {global_avg_power:.2f} W")
    print(f"\n动态负载 (马尔可夫链驱动):")
    print(f"  TTE 调和平均: {dyn_harmonic_mean:.2f} h")
    print(f"  TTE 算术平均: {dyn_arithmetic_mean:.2f} h (对比参考)")
    print(f"  TTE 标准差: {dyn_std:.2f} h")
    print(f"  TTE 范围: [{min(dynamic_ttes):.2f}, {max(dynamic_ttes):.2f}] h")
    print(f"\n恒定负载 (固定功率={global_avg_power:.2f}W):")
    print(f"  TTE: {tte_const:.2f} h (确定性结果)")
    print(f"\n差异分析:")
    print(f"  动态 vs 恒定 TTE 差异: {tte_diff_pct:+.2f}%")
    
    if tte_diff_pct < 0:
        print("  结论: 动态负载的电池续航 < 恒定负载")
        print("  原因: 高功率阶段的温升和非线性损耗导致额外能量消耗")
    else:
        print("  结论: 动态负载的电池续航 >= 恒定负载")
    
    results['statistics'] = {
        'dynamic_mean': dyn_harmonic_mean,  # 使用调和平均
        'dynamic_arithmetic_mean': dyn_arithmetic_mean,
        'dynamic_std': dyn_std,
        'constant_mean': tte_const,
        'constant_std': 0.0,  # 恒定负载无标准差
        'avg_power': global_avg_power,
        'tte_diff_pct': tte_diff_pct
    }
    
    return results


# ==========================================
# 可视化
# ==========================================

def plot_comparison(results, save_path=None):
    """
    绘制对比分析图
    
    Parameters:
    -----------
    results : dict
        compare_dynamic_vs_constant 返回的结果
    save_path : str, optional
        保存路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    hist_dyn = results['sample_dynamic_history']
    hist_const = results['sample_constant_history']
    avg_power = results['sample_avg_power']
    stats = results['statistics']
    
    # ===== 左上: SOC 对比 =====
    ax1 = axes[0, 0]
    ax1.plot(hist_dyn['time_h'], hist_dyn['soc'], 
             'b-', linewidth=2, label='Dynamic Load (Markov)')
    ax1.plot(hist_const['time_h'], hist_const['soc'], 
             'r--', linewidth=2, label=f'Constant Load ({avg_power:.1f}W)')
    ax1.set_xlabel('Time (Hours)', fontsize=11)
    ax1.set_ylabel('State of Charge (SOC)', fontsize=11)
    ax1.set_title('SOC Evolution Comparison', fontsize=12)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.05])
    
    # 添加 TTE 标注 (使用代表性样本的 TTE)
    tte_dyn = results.get('sample_dynamic_tte', results['dynamic_ttes'][0])
    tte_const = results.get('constant_tte', results['constant_ttes'][0])
    ax1.axvline(x=tte_dyn, color='blue', linestyle=':', alpha=0.7)
    ax1.axvline(x=tte_const, color='red', linestyle=':', alpha=0.7)
    ax1.text(tte_dyn, 0.5, f'TTE={tte_dyn:.1f}h', color='blue', fontsize=9, 
             rotation=90, va='center', ha='right')
    ax1.text(tte_const, 0.5, f'TTE={tte_const:.1f}h', color='red', fontsize=9, 
             rotation=90, va='center', ha='left')
    
    # ===== 右上: 功率对比 =====
    ax2 = axes[0, 1]
    ax2.plot(hist_dyn['time_h'], hist_dyn['power'], 
             'b-', linewidth=1, alpha=0.7, label='Dynamic Load')
    ax2.axhline(y=avg_power, color='r', linestyle='--', linewidth=2, 
                label=f'Average Power ({avg_power:.2f}W)')
    ax2.set_xlabel('Time (Hours)', fontsize=11)
    ax2.set_ylabel('Power (W)', fontsize=11)
    ax2.set_title('Power Consumption Profile', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # ===== 左下: 温度对比 =====
    ax3 = axes[1, 0]
    ax3.plot(hist_dyn['time_h'], hist_dyn['temp_c'], 
             'b-', linewidth=1.5, label='Dynamic Load')
    ax3.plot(hist_const['time_h'], hist_const['temp_c'], 
             'r--', linewidth=1.5, label='Constant Load')
    ax3.axhline(y=45, color='orange', linestyle=':', alpha=0.7, 
                label='Thermal Throttling (45°C)')
    ax3.set_xlabel('Time (Hours)', fontsize=11)
    ax3.set_ylabel('Battery Temperature (°C)', fontsize=11)
    ax3.set_title('Temperature Evolution', fontsize=12)
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    
    # ===== 右下: TTE 统计对比 (改进版) =====
    ax4 = axes[1, 1]
    
    # 动态负载: 箱线图
    bp = ax4.boxplot([results['dynamic_ttes']], positions=[1], patch_artist=True, 
                     widths=0.4)
    bp['boxes'][0].set_facecolor('#3498db')
    bp['boxes'][0].set_alpha(0.6)
    
    # 恒定负载: 水平参考线（单一确定值）
    const_tte = results['constant_tte'] if 'constant_tte' in results else results['constant_ttes'][0]
    ax4.axhline(y=const_tte, color='#e74c3c', linestyle='--', linewidth=2.5, 
                label=f'Constant Load: {const_tte:.2f}h')
    
    # 添加动态负载均值标注
    dyn_mean = stats['dynamic_mean']
    ax4.scatter([1], [dyn_mean], color='#3498db', s=100, marker='D', 
               edgecolors='white', linewidths=2, zorder=5)
    ax4.text(1.15, dyn_mean, f'Mean: {dyn_mean:.2f}h', 
            fontsize=10, va='center', color='#3498db', fontweight='bold')
    
    # 添加恒定负载标注
    ax4.text(1.5, const_tte + 0.1, f'Constant: {const_tte:.2f}h', 
            fontsize=10, va='bottom', ha='center', color='#e74c3c', fontweight='bold')
    
    ax4.set_ylabel('Time-to-Empty (Hours)', fontsize=11)
    ax4.set_title('TTE Comparison\n(Same Average Power)', fontsize=12)
    ax4.set_xticks([1])
    ax4.set_xticklabels(['Dynamic\nLoad'])
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.legend(loc='upper right')
    
    # 添加差异百分比
    diff_pct = stats['tte_diff_pct']
    y_range = ax4.get_ylim()[1] - ax4.get_ylim()[0]
    ax4.text(1, ax4.get_ylim()[0] + 0.05 * y_range, 
             f'Difference: {diff_pct:+.1f}%', 
             fontsize=11, ha='center', fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n图像已保存至: {save_path}")
    
    plt.show()
    
    return fig


def plot_single_comparison(results, save_path=None):
    """
    绘制单张简洁对比图（适合论文使用）
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    hist_dyn = results['sample_dynamic_history']
    hist_const = results['sample_constant_history']
    avg_power = results['sample_avg_power']
    stats = results['statistics']
    
    # 绘制 SOC 曲线
    ax.plot(hist_dyn['time_h'], hist_dyn['soc'], 
            'b-', linewidth=2.5, label='Dynamic Load (Markov Chain)')
    ax.plot(hist_const['time_h'], hist_const['soc'], 
            'r--', linewidth=2.5, label=f'Constant Load (P = {avg_power:.1f} W)')
    
    ax.set_xlabel('Time (Hours)', fontsize=13)
    ax.set_ylabel('State of Charge (SOC)', fontsize=13)
    ax.set_title('SOC Evolution: Dynamic vs Constant Load\n(Same Average Power)', fontsize=14)
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])
    ax.set_xlim([0, max(hist_dyn['time_h'][-1], hist_const['time_h'][-1]) * 1.05])
    
    # 添加 TTE 标注 (使用代表性样本的 TTE)
    tte_dyn = results.get('sample_dynamic_tte', results['dynamic_ttes'][0])
    tte_const = results.get('constant_tte', results['constant_ttes'][0])
    
    ax.axvline(x=tte_dyn, color='blue', linestyle=':', alpha=0.7, linewidth=1.5)
    ax.axvline(x=tte_const, color='red', linestyle=':', alpha=0.7, linewidth=1.5)
    
    # 添加差异说明框
    diff_pct = stats['tte_diff_pct']
    textstr = (f'Dynamic TTE: {stats["dynamic_mean"]:.2f} h\n'
               f'Constant TTE: {stats["constant_mean"]:.2f} h\n'
               f'Difference: {diff_pct:+.1f}%')
    
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.02, 0.25, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=props)
    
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
    主函数：执行动态 vs 恒定负载对比分析
    """
    print("\n" + "=" * 70)
    print("      动态负载 vs 恒定负载 对比分析")
    print("      (验证非线性效应对电池续航的影响)")
    print("=" * 70 + "\n")
    
    # 进行对比分析
    results = compare_dynamic_vs_constant(
        n_trials=10,      # 10次马尔可夫仿真取平均
        t_env=298.15,     # 25°C
        max_hours=24
    )
    
    # 绘制详细对比图
    plot_comparison(results, save_path='./output/Analysis_Dynamic_vs_Constant.png')
    
    # 绘制简洁对比图（适合论文）
    plot_single_comparison(results, save_path='./output/Analysis_Dynamic_vs_Constant_Simple.png')
    
    print("\n" + "=" * 70)
    print("分析完成！")
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    results = main()
