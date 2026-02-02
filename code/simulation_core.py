"""
simulation_core.py - 电池仿真核心求解器
=============================================

本模块包含电池仿真的核心数值求解器和仿真引擎：

核心功能:
---------
1. rk4_step_coupled()
   - RK4 四阶龙格-库塔积分器
   - 处理功率-温度耦合关系

2. run_simulation()
   - 固定场景仿真
   - 确定性轨迹计算

3. run_simulation_markov()
   - 马尔可夫链驱动的场景切换仿真
   - 支持时变/非时变模型

4. run_monte_carlo_tte()
   - 蒙特卡洛续航时间估计
   - 提供统计分布

作者: MCM2026 Team
更新: 2026-01-31
"""

import numpy as np
from battery_physics import LiIonBattery
from scenarios import SCENARIOS
from power_models import get_dynamic_power, AdvancedPowerModel
from markov_models import MarkovScenarioModel, TimeVaryingMarkovModel

# ==========================================
# RK4 积分器
# ==========================================

def rk4_step_coupled(battery, t, state, dt, scenario_name, override_params=None):
    """
    执行一步 RK4 积分，同时处理 功率-温度 的耦合关系。
    
    Parameters:
    -----------
    battery : LiIonBattery
        电池物理模型实例
    t : float
        当前时间 (秒)
    state : np.ndarray
        当前状态 [SOC, T_bat, SOH]
    dt : float
        时间步长 (秒)
    scenario_name : str
        场景名称
    override_params : dict, optional
        临时覆盖场景参数（用于灵敏度分析）
        
    Returns:
    --------
    new_state : np.ndarray
        更新后的状态
    I_final : float
        最终电流 (A)
    V_final : float
        最终电压 (V)
    ok_final : bool
        是否成功
    p_final : float
        最终功率 (W)
    """
    # 辅助函数：获取当前条件下的功率
    def get_p(time, s):
        # 如果有参数覆盖（用于推荐/灵敏度分析）
        if override_params:
            # 临时构建一个混合配置
            base_cfg = SCENARIOS.get(scenario_name).copy()
            base_cfg.update(override_params)
            model = AdvancedPowerModel()
            return model.calculate_power(time, s, base_cfg)
        else:
            return get_dynamic_power(time, s, scenario_name)

    # K1
    p1 = get_p(t, state)
    k1, I1, V1, ok1 = battery.compute_derivatives(t, state, p1)
    if not ok1: return state, I1, V1, False, p1

    # K2
    state_k2 = state + k1 * dt / 2
    p2 = get_p(t + dt/2, state_k2)
    k2, I2, V2, ok2 = battery.compute_derivatives(t + dt/2, state_k2, p2)
    if not ok2: return state, I2, V2, False, p2

    # K3
    state_k3 = state + k2 * dt / 2
    p3 = get_p(t + dt/2, state_k3)
    k3, I3, V3, ok3 = battery.compute_derivatives(t + dt/2, state_k3, p3)
    if not ok3: return state, I3, V3, False, p3

    # K4
    state_k4 = state + k3 * dt
    p4 = get_p(t + dt, state_k4)
    k4, I4, V4, ok4 = battery.compute_derivatives(t + dt, state_k4, p4)
    if not ok4: return state, I4, V4, False, p4

    # Update
    new_state = state + (k1 + 2*k2 + 2*k3 + k4) * dt / 6
    
    # Final values for logging
    p_final = get_p(t + dt, new_state)
    _, I_final, V_final, ok_final = battery.compute_derivatives(t + dt, new_state, p_final)

    return new_state, I_final, V_final, ok_final, p_final


# ==========================================
# 固定场景仿真
# ==========================================

def run_simulation(scenario_name, t_env=298.15, soh=1.0, 
                   override_params=None, max_hours=24):
    """
    运行单次完整仿真（固定场景）
    
    Parameters:
    -----------
    scenario_name : str
        场景名称 (来自 SCENARIOS)
    t_env : float
        环境温度 (K)
    soh : float
        初始健康度 [0,1]
    override_params : dict, optional
        覆盖场景参数
    max_hours : float
        最大仿真时长 (小时)
        
    Returns:
    --------
    tte : float
        续航时间 (小时)
    history : dict
        时序数据字典
    """
    battery = LiIonBattery(T_env=t_env)
    state = np.array([1.0, t_env, soh])
    
    dt = 1.0  # 1秒精度
    curr_time = 0
    max_time = max_hours * 3600
    
    history = {
        'time_h': [], 'soc': [], 'voltage': [], 
        'temp_c': [], 'power': []
    }
    
    while curr_time < max_time:
        new_state, I_now, V_term, success, P_now = rk4_step_coupled(
            battery, curr_time, state, dt, scenario_name, override_params
        )
        
        # 记录数据 (每 60s)
        if curr_time % 60 == 0:
            history['time_h'].append(curr_time / 3600.0)
            history['soc'].append(state[0])
            history['voltage'].append(V_term)
            history['temp_c'].append(state[1] - 273.15)
            history['power'].append(P_now)
            
        if not success or new_state[0] <= 0.0:
            history['time_h'].append(curr_time / 3600.0)
            history['soc'].append(state[0])
            history['voltage'].append(V_term)
            history['temp_c'].append(state[1] - 273.15)
            history['power'].append(P_now)
            break
            
        state = new_state
        curr_time += dt
        
    return curr_time / 3600.0, history


# ==========================================
# 马尔可夫场景仿真
# ==========================================

def run_simulation_markov(t_env=298.15, soh=1.0, max_hours=24, 
                          use_time_varying=True, seed=None, start_hour=8,
                          user_type='default'):
    """
    基于马尔可夫链状态转移的仿真
    
    场景会根据转移概率动态切换，更真实地模拟用户行为。
    
    Parameters:
    -----------
    t_env : float
        环境温度 (K)
    soh : float
        初始 SOH
    max_hours : float
        最大仿真时长 (小时)
    use_time_varying : bool
        是否使用时变马尔可夫（考虑一天中不同时段）
    seed : int
        随机种子
    start_hour : int
        仿真开始的小时 (0-23)
    user_type : str
        用户类型: 'default', 'heavy', 'light'
        - 'default': 默认用户行为
        - 'heavy': 重度用户（高频游戏、视频、社交）
        - 'light': 轻度用户（多待机、阅读）
        
    Returns:
    --------
    tte : float
        续航时间 (小时)
    history : dict
        时序数据
    transitions : list
        状态转换记录 [(time, from, to), ...]
    """
    battery = LiIonBattery(T_env=t_env)
    state = np.array([1.0, t_env, soh])
    
    # 初始化马尔可夫模型 - 根据用户类型选择配置
    if user_type == 'heavy':
        transition_matrix = MarkovScenarioModel.get_heavy_user_matrix()
        state_durations = MarkovScenarioModel.get_heavy_user_durations()
    elif user_type == 'light':
        transition_matrix = MarkovScenarioModel.get_light_user_matrix()
        state_durations = MarkovScenarioModel.get_light_user_durations()
    else:
        transition_matrix = None
        state_durations = None
    
    if use_time_varying:
        markov = TimeVaryingMarkovModel(
            transition_matrix=transition_matrix,
            state_durations=state_durations
        )
    else:
        markov = MarkovScenarioModel(
            transition_matrix=transition_matrix,
            state_durations=state_durations
        )
    markov.initialize('Idle', seed=seed)
    
    dt = 1.0  # 1秒精度
    curr_time = 0
    max_time = max_hours * 3600
    global_time = start_hour * 3600  # 一天中的时间
    
    history = {
        'time_h': [], 'soc': [], 'voltage': [], 'temp_c': [], 
        'power': [], 'scenario': []
    }
    transitions = []
    prev_scenario = 'Idle'
    
    while curr_time < max_time:
        # 马尔可夫状态转移
        if use_time_varying:
            current_scenario, changed = markov.step(dt, global_time)
        else:
            current_scenario, changed = markov.step(dt)
        
        # 记录状态转换
        if changed:
            transitions.append((
                curr_time / 3600.0, prev_scenario, current_scenario
            ))
            prev_scenario = current_scenario
        
        # 使用当前场景计算功率并积分
        new_state, I_now, V_term, success, P_now = rk4_step_coupled(
            battery, curr_time, state, dt, current_scenario
        )
        
        # 记录数据 (每 60s)
        if curr_time % 60 == 0:
            history['time_h'].append(curr_time / 3600.0)
            history['soc'].append(state[0])
            history['voltage'].append(V_term)
            history['temp_c'].append(state[1] - 273.15)
            history['power'].append(P_now)
            history['scenario'].append(current_scenario)
            
        if not success or new_state[0] <= 0.0:
            break
            
        state = new_state
        curr_time += dt
        global_time += dt
        
    return curr_time / 3600.0, history, transitions


# ==========================================
# 蒙特卡洛仿真
# ==========================================

def run_monte_carlo_tte(n_samples=100, t_env=298.15, soh=1.0, max_hours=24):
    """
    蒙特卡洛仿真：估计续航时间的概率分布
    
    Parameters:
    -----------
    n_samples : int
        采样次数
    t_env : float
        环境温度 (K)
    soh : float
        初始健康度
    max_hours : float
        最大仿真时长
        
    Returns:
    --------
    tte_samples : np.ndarray
        续航时间样本数组
    statistics : dict
        统计量字典
    """
    tte_samples = []
    
    for i in range(n_samples):
        tte, _, _ = run_simulation_markov(
            t_env=t_env, soh=soh, max_hours=max_hours,
            use_time_varying=True, seed=i
        )
        tte_samples.append(tte)
        
        if (i + 1) % 20 == 0:
            print(f"  Monte Carlo: {i+1}/{n_samples} samples completed")
    
    tte_samples = np.array(tte_samples)
    
    statistics = {
        'mean': np.mean(tte_samples),
        'std': np.std(tte_samples),
        'median': np.median(tte_samples),
        'percentile_5': np.percentile(tte_samples, 5),
        'percentile_95': np.percentile(tte_samples, 95),
        'min': np.min(tte_samples),
        'max': np.max(tte_samples)
    }
    
    return tte_samples, statistics


# ==========================================
# 自定义马尔可夫仿真
# ==========================================

def run_simulation_with_custom_markov(transition_matrix, state_durations, 
                                      t_env=298.15, soh=1.0, max_hours=24, 
                                      seed=None):
    """
    使用自定义马尔可夫转移矩阵进行仿真
    
    Parameters:
    -----------
    transition_matrix : np.ndarray
        状态转移概率矩阵
    state_durations : dict
        各状态平均持续时间
    其他参数同 run_simulation_markov
        
    Returns:
    --------
    同 run_simulation_markov
    """
    battery = LiIonBattery(T_env=t_env)
    state = np.array([1.0, t_env, soh])
    
    # 使用自定义参数初始化马尔可夫模型
    markov = MarkovScenarioModel(
        transition_matrix=transition_matrix,
        state_durations=state_durations
    )
    markov.initialize('Idle', seed=seed)
    
    dt = 1.0
    curr_time = 0
    max_time = max_hours * 3600
    
    history = {
        'time_h': [], 'soc': [], 'voltage': [], 'temp_c': [], 
        'power': [], 'scenario': []
    }
    transitions = []
    prev_scenario = 'Idle'
    
    while curr_time < max_time:
        current_scenario, changed = markov.step(dt)
        
        if changed:
            transitions.append((
                curr_time / 3600.0, prev_scenario, current_scenario
            ))
            prev_scenario = current_scenario
        
        new_state, I_now, V_term, success, P_now = rk4_step_coupled(
            battery, curr_time, state, dt, current_scenario
        )
        
        if curr_time % 60 == 0:
            history['time_h'].append(curr_time / 3600.0)
            history['soc'].append(state[0])
            history['voltage'].append(V_term)
            history['temp_c'].append(state[1] - 273.15)
            history['power'].append(P_now)
            history['scenario'].append(current_scenario)
            
        if not success or new_state[0] <= 0.0:
            break
            
        state = new_state
        curr_time += dt
        
    return curr_time / 3600.0, history, transitions
