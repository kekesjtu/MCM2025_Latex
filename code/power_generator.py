"""
power_generator.py - 马尔可夫功耗序列生成器
=============================================

结合马尔可夫状态转移与功耗模型的序列生成器，用于：
1. 生成真实感的用户行为-功耗时序数据
2. Monte Carlo 仿真：多次采样评估续航分布
3. 灵敏度分析：观察行为模式对续航的影响

作者: MCM2026 Team
更新: 2026-01-31
"""

import numpy as np
from markov_models import MarkovScenarioModel, TimeVaryingMarkovModel
from power_models import AdvancedPowerModel
from scenarios import SCENARIOS


# ==========================================
# 马尔可夫功耗生成器
# ==========================================

class MarkovPowerGenerator:
    """
    结合马尔可夫链与功耗模型的序列生成器
    """
    
    def __init__(self, use_time_varying=True, seed=None):
        """
        Parameters:
        -----------
        use_time_varying : bool
            是否使用时变马尔可夫模型（考虑一天中不同时段）
        seed : int, optional
            随机种子，用于可重复性
        """
        if use_time_varying:
            self.markov = TimeVaryingMarkovModel()
        else:
            self.markov = MarkovScenarioModel()
            
        self.power_model = AdvancedPowerModel()
        self.seed = seed
        
    def generate_power_sequence(self, total_time, dt, battery_state=None, 
                                initial_scenario='Idle', start_hour=8):
        """
        生成功耗时序数据
        
        Parameters:
        -----------
        total_time : float
            总时间 (秒)
        dt : float
            时间步长 (秒)
        battery_state : np.ndarray, optional
            电池状态 [soc, T_bat, soh]，用于温度反馈
        initial_scenario : str
            初始场景
        start_hour : int
            仿真开始时的小时 (0-23)
            
        Returns:
        --------
        result : dict
            'times': 时间序列
            'powers': 功率序列
            'scenarios': 场景序列
            'transitions': 状态转换记录 [(time, from, to), ...]
        """
        self.markov.initialize(initial_scenario, seed=self.seed)
        
        # 默认电池状态
        if battery_state is None:
            battery_state = np.array([1.0, 298.15, 1.0])
        
        times = []
        powers = []
        scenarios = []
        transitions = []
        
        t = 0
        global_time = start_hour * 3600  # 转换为秒
        prev_state = initial_scenario
        
        while t < total_time:
            # 获取当前场景
            if isinstance(self.markov, TimeVaryingMarkovModel):
                current_state, changed = self.markov.step(dt, global_time)
            else:
                current_state, changed = self.markov.step(dt)
            
            # 记录状态转换
            if changed:
                transitions.append((t, prev_state, current_state))
                prev_state = current_state
            
            # 计算功耗
            cfg = SCENARIOS.get(current_state, SCENARIOS['Idle'])
            power = self.power_model.calculate_power(t, battery_state, cfg)
            
            times.append(t)
            powers.append(power)
            scenarios.append(current_state)
            
            t += dt
            global_time += dt
            
        return {
            'times': np.array(times),
            'powers': np.array(powers),
            'scenarios': scenarios,
            'transitions': transitions
        }
    
    def monte_carlo_tte_distribution(self, n_samples=100, 
                                      battery_capacity_wh=15.0,
                                      max_time=86400, dt=60):
        """
        蒙特卡洛仿真：估计续航时间分布
        
        Parameters:
        -----------
        n_samples : int
            采样次数
        battery_capacity_wh : float
            电池容量 (Wh)
        max_time : float
            最大仿真时间 (秒)
        dt : float
            时间步长 (秒)
            
        Returns:
        --------
        tte_samples : np.ndarray
            续航时间样本 (小时)
        statistics : dict
            统计量（均值、标准差、百分位数）
        """
        tte_samples = []
        
        for i in range(n_samples):
            self.seed = i  # 不同的种子
            result = self.generate_power_sequence(max_time, dt)
            
            # 简化计算：积分功耗直到耗尽
            cumulative_energy = np.cumsum(result['powers'] * dt / 3600)  # Wh
            
            # 找到耗尽时刻
            exhausted_idx = np.searchsorted(
                cumulative_energy, 
                battery_capacity_wh
            )
            if exhausted_idx < len(result['times']):
                tte = result['times'][exhausted_idx] / 3600  # 小时
            else:
                tte = max_time / 3600
                
            tte_samples.append(tte)
            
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
    
    def get_expected_power_profile(self):
        """
        基于稳态分布计算期望功率曲线
        
        Returns:
        --------
        expected_power : float
            长期平均功率 (W)
        scenario_powers : dict
            各场景的功率
        weights : dict
            稳态分布（各场景的占比）
        """
        weights = self.markov.get_stationary_distribution()
        battery_state = np.array([0.5, 298.15, 1.0])  # 参考状态
        
        scenario_powers = {}
        expected_power = 0.0
        
        for scenario, prob in weights.items():
            cfg = SCENARIOS.get(scenario, SCENARIOS['Idle'])
            power = self.power_model.calculate_power(
                0, battery_state, cfg
            )
            scenario_powers[scenario] = power
            expected_power += power * prob
            
        return expected_power, scenario_powers, weights
    
    def compare_user_profiles(self, profiles, n_samples=50):
        """
        对比不同用户画像的功耗和续航
        
        Parameters:
        -----------
        profiles : dict
            {profile_name: (transition_matrix, durations)}
        n_samples : int
            每个画像的采样次数
            
        Returns:
        --------
        comparison : dict
            {profile_name: {'tte_mean', 'tte_std', 'power_mean'}}
        """
        comparison = {}
        
        for profile_name, (matrix, durations) in profiles.items():
            # 创建自定义马尔可夫模型
            custom_markov = MarkovScenarioModel(
                transition_matrix=matrix,
                state_durations=durations
            )
            
            # 临时替换
            original_markov = self.markov
            self.markov = custom_markov
            
            # 蒙特卡洛仿真
            tte_samples, stats = self.monte_carlo_tte_distribution(
                n_samples=n_samples
            )
            
            # 计算平均功耗
            expected_power, _, _ = self.get_expected_power_profile()
            
            comparison[profile_name] = {
                'tte_mean': stats['mean'],
                'tte_std': stats['std'],
                'power_mean': expected_power
            }
            
            # 恢复原马尔可夫模型
            self.markov = original_markov
            
        return comparison
