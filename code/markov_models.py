"""
markov_models.py - 马尔可夫链用户行为模型
=============================================

基于马尔可夫链的用户行为状态转移模型，用于模拟真实的使用模式。

核心类:
-------
1. MarkovScenarioModel
   - 基础马尔可夫链状态转移模型
   - 支持重度/轻度用户配置
   - 稳态分布计算

2. TimeVaryingMarkovModel
   - 时变马尔可夫模型
   - 考虑一天中不同时段的行为差异

作者: MCM2026 Team
更新: 2026-01-31
"""

import numpy as np


# ==========================================
# 基础马尔可夫链模型
# ==========================================

class MarkovScenarioModel:
    """
    基于马尔可夫链的用户行为状态转移模型
    
    优势：
    1. 捕捉用户行为的时间相关性（当前状态依赖于前一状态）
    2. 模拟真实的场景切换模式（如：游戏后通常会休息）
    3. 可嵌入时间因素（早/午/晚的转移概率不同）
    4. 支持稳态分析（长期行为分布）
    """
    
    def __init__(self, states=None, transition_matrix=None, 
                 state_durations=None):
        """
        Parameters:
        -----------
        states : list, optional
            状态名称列表，对应场景名称
        transition_matrix : np.ndarray, optional
            状态转移概率矩阵 P[i,j] = P(下一状态=j | 当前状态=i)
        state_durations : dict, optional
            每个状态的平均持续时间 (秒)，服从指数分布
        """
        # 默认状态空间
        self.states = states or [
            'Idle',              # 0: 待机
            'Reading_Dark',      # 1: 阅读
            'Social_Browsing',   # 2: 社交/浏览
            'Video_Streaming',   # 3: 视频
            'Gaming_Heavy',      # 4: 游戏
            'Navigation_Outdoor',# 5: 导航
            'Call_Active',       # 6: 通话
            'Video_WeakSignal'   # 7: 弱网场景
        ]
        self.n_states = len(self.states)
        self.state_to_idx = {s: i for i, s in enumerate(self.states)}
        
        # 转移矩阵
        if transition_matrix is None:
            self.P = self._default_transition_matrix()
        else:
            self.P = transition_matrix
            
        # 状态平均持续时间
        self.durations = state_durations or {
            'Idle': 300,               # 5分钟
            'Reading_Dark': 1200,      # 20分钟
            'Social_Browsing': 900,    # 15分钟
            'Video_Streaming': 1800,   # 30分钟
            'Gaming_Heavy': 2400,      # 40分钟
            'Navigation_Outdoor': 1800,# 30分钟
            'Call_Active': 600,        # 10分钟
            'Video_WeakSignal': 600    # 10分钟
        }
        
        # 当前状态追踪
        self.current_state_idx = 0
        self.time_in_state = 0.0
        self.state_end_time = 0.0
        
    def _default_transition_matrix(self):
        """
        构建默认转移矩阵 - 基于真实用户行为模式
        
        设计原则：
        - 对角线为0（禁止自转移），确保持续时间语义正确
        - 游戏后倾向于休息(Idle/Reading)
        - 导航通常持续较长，结束后可能待机
        - 通话后可能继续社交或待机
        - 待机可以转移到任何活动
        
        状态顺序: [Idle, Reading, Social, Video, Gaming, Navi, Call, WeakSignal]
        """
        # 对角线=0，每行归一化到1
        P = np.array([
            # From Idle (0) - 可以转移到任何活动
            [0.00, 0.20, 0.30, 0.20, 0.12, 0.06, 0.07, 0.05],
            # From Reading_Dark (1) - 转向轻度活动
            [0.40, 0.00, 0.25, 0.15, 0.07, 0.03, 0.06, 0.04],
            # From Social_Browsing (2) - 可能各种活动
            [0.20, 0.18, 0.00, 0.28, 0.12, 0.04, 0.12, 0.06],
            # From Video_Streaming (3) - 视频后轻度活动
            [0.30, 0.15, 0.30, 0.00, 0.08, 0.04, 0.08, 0.05],
            # From Gaming_Heavy (4) - 游戏后需要休息
            [0.45, 0.18, 0.20, 0.10, 0.00, 0.02, 0.03, 0.02],
            # From Navigation_Outdoor (5) - 导航结束后
            [0.40, 0.12, 0.18, 0.08, 0.04, 0.00, 0.10, 0.08],
            # From Call_Active (6) - 通话后
            [0.30, 0.12, 0.35, 0.10, 0.04, 0.04, 0.00, 0.05],
            # From Video_WeakSignal (7) - 弱网后换活动
            [0.35, 0.15, 0.22, 0.15, 0.05, 0.03, 0.05, 0.00],
        ])
        return P
    
    # ========================================
    # 用户画像配置
    # ========================================
    
    @staticmethod
    def get_heavy_user_matrix():
        """
        重度用户转移矩阵
        
        特点：
        - 对角线为0（禁止自转移）
        - 高频游戏、视频、社交
        - 较少待机和阅读
        - 游戏后仍倾向高强度活动（视频、社交）
        
        状态顺序: [Idle, Reading, Social, Video, Gaming, Navi, Call, WeakSignal]
        """
        P = np.array([
            # From Idle - 快速进入高强度活动
            [0.00, 0.06, 0.32, 0.28, 0.22, 0.04, 0.05, 0.03],
            # From Reading - 不爱阅读，快速切换
            [0.15, 0.00, 0.35, 0.28, 0.14, 0.02, 0.04, 0.02],
            # From Social - 继续高强度
            [0.10, 0.05, 0.00, 0.35, 0.38, 0.03, 0.06, 0.03],
            # From Video - 继续娱乐
            [0.12, 0.05, 0.30, 0.00, 0.42, 0.03, 0.05, 0.03],
            # From Gaming - 游戏后仍活跃（视频/社交）
            [0.18, 0.05, 0.32, 0.38, 0.00, 0.02, 0.03, 0.02],
            # From Navigation
            [0.20, 0.05, 0.28, 0.22, 0.18, 0.00, 0.04, 0.03],
            # From Call - 通话后继续社交
            [0.15, 0.05, 0.40, 0.22, 0.12, 0.03, 0.00, 0.03],
            # From WeakSignal
            [0.15, 0.05, 0.30, 0.28, 0.15, 0.03, 0.04, 0.00],
        ])
        return P
    
    @staticmethod
    def get_light_user_matrix():
        """
        轻度用户转移矩阵
        
        特点：
        - 对角线为0（禁止自转移）
        - 大量待机和阅读
        - 很少游戏
        - 偶尔通话和导航
        - 低社交媒体使用
        
        状态顺序: [Idle, Reading, Social, Video, Gaming, Navi, Call, WeakSignal]
        """
        P = np.array([
            # From Idle - 偏向阅读等轻度活动
            [0.00, 0.45, 0.22, 0.15, 0.04, 0.06, 0.06, 0.02],
            # From Reading - 喜欢阅读，倾向低功耗
            [0.55, 0.00, 0.18, 0.12, 0.02, 0.05, 0.06, 0.02],
            # From Social - 快速回到低功耗
            [0.40, 0.30, 0.00, 0.15, 0.03, 0.05, 0.05, 0.02],
            # From Video - 偶尔看视频后休息
            [0.45, 0.28, 0.15, 0.00, 0.02, 0.04, 0.04, 0.02],
            # From Gaming - 很少游戏，之后立刻休息
            [0.55, 0.25, 0.12, 0.04, 0.00, 0.02, 0.01, 0.01],
            # From Navigation
            [0.40, 0.25, 0.15, 0.08, 0.02, 0.00, 0.08, 0.02],
            # From Call
            [0.42, 0.28, 0.18, 0.06, 0.01, 0.03, 0.00, 0.02],
            # From WeakSignal
            [0.48, 0.28, 0.12, 0.06, 0.01, 0.02, 0.03, 0.00],
        ])
        return P
    
    @staticmethod
    def get_heavy_user_durations():
        """重度用户的状态持续时间 - 高强度活动持续更久"""
        return {
            'Idle': 180,               # 3分钟 - 很快就开始用
            'Reading_Dark': 300,       # 5分钟 - 不太爱阅读
            'Social_Browsing': 1200,   # 20分钟 - 社交时间长
            'Video_Streaming': 2700,   # 45分钟 - 视频时间长
            'Gaming_Heavy': 3600,      # 60分钟 - 游戏时间很长
            'Navigation_Outdoor': 1800,# 30分钟
            'Call_Active': 600,        # 10分钟
            'Video_WeakSignal': 900    # 15分钟
        }
    
    @staticmethod
    def get_light_user_durations():
        """轻度用户的状态持续时间 - 低强度活动持续更久"""
        return {
            'Idle': 600,               # 10分钟 - 经常待机
            'Reading_Dark': 1800,      # 30分钟 - 喜欢阅读
            'Social_Browsing': 600,    # 10分钟 - 社交时间短
            'Video_Streaming': 900,    # 15分钟 - 偶尔看视频
            'Gaming_Heavy': 600,       # 10分钟 - 很少游戏
            'Navigation_Outdoor': 1200,# 20分钟
            'Call_Active': 300,        # 5分钟
            'Video_WeakSignal': 300    # 5分钟
        }
    
    # ========================================
    # 核心方法
    # ========================================
    
    def get_stationary_distribution(self):
        """
        计算稳态分布 π，满足 πP = π
        用于分析长期用户行为比例
        
        Returns:
        --------
        stationary : dict
            {state_name: probability}
        """
        # 特征值方法求稳态分布
        eigenvalues, eigenvectors = np.linalg.eig(self.P.T)
        # 找到特征值为1的特征向量
        idx = np.argmin(np.abs(eigenvalues - 1.0))
        stationary = np.real(eigenvectors[:, idx])
        stationary = stationary / stationary.sum()  # 归一化
        
        return dict(zip(self.states, stationary))
    
    def initialize(self, initial_state='Idle', seed=None):
        """
        初始化马尔可夫链
        
        Parameters:
        -----------
        initial_state : str
            初始状态名称
        seed : int, optional
            随机种子
        """
        if seed is not None:
            np.random.seed(seed)
        
        self.current_state_idx = self.state_to_idx.get(initial_state, 0)
        self.time_in_state = 0.0
        
        # 使用指数分布采样持续时间
        mean_duration = self.durations[self.states[self.current_state_idx]]
        self.state_end_time = np.random.exponential(mean_duration)
        
    def step(self, dt):
        """
        时间推进一步，返回当前状态名
        
        Parameters:
        -----------
        dt : float
            时间步长 (秒)
            
        Returns:
        --------
        current_state : str
            当前场景名称
        state_changed : bool
            是否发生状态切换
        """
        self.time_in_state += dt
        state_changed = False
        
        # 检查是否需要状态转移
        if self.time_in_state >= self.state_end_time:
            # 按转移概率采样下一状态
            probs = self.P[self.current_state_idx]
            next_state_idx = np.random.choice(self.n_states, p=probs)
            
            self.current_state_idx = next_state_idx
            self.time_in_state = 0.0
            
            # 采样新状态的持续时间
            mean_duration = self.durations[self.states[self.current_state_idx]]
            self.state_end_time = np.random.exponential(mean_duration)
            state_changed = True
            
        return self.states[self.current_state_idx], state_changed
    
    def get_current_state(self):
        """获取当前状态名"""
        return self.states[self.current_state_idx]
    
    def simulate_sequence(self, total_time, dt=1.0):
        """
        生成完整的状态序列
        
        Parameters:
        -----------
        total_time : float
            总仿真时间 (秒)
        dt : float
            时间步长 (秒)
            
        Returns:
        --------
        times : np.ndarray
            时间序列
        states : list of str
            状态序列
        """
        self.initialize()
        times = []
        states = []
        
        t = 0
        while t < total_time:
            state, _ = self.step(dt)
            times.append(t)
            states.append(state)
            t += dt
            
        return np.array(times), states


# ==========================================
# 时变马尔可夫模型
# ==========================================

class TimeVaryingMarkovModel(MarkovScenarioModel):
    """
    时变马尔可夫模型 - 转移概率随时间变化
    
    模拟一天中不同时段的行为模式差异：
    - 早晨 (6-12): 倾向于阅读新闻、社交
    - 白天 (12-18): 工作相关、导航
    - 傍晚 (18-23): 视频、游戏
    - 深夜 (23-6): 低活动度
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.time_of_day = 0  # 一天中的秒数
        
    def _get_time_period(self, t):
        """
        根据时间返回时段
        
        Parameters:
        -----------
        t : float
            一天中的秒数 (0-86400)
            
        Returns:
        --------
        period : str
            'morning', 'daytime', 'evening', 'night'
        """
        hour = (t / 3600) % 24
        if 6 <= hour < 12:
            return 'morning'
        elif 12 <= hour < 18:
            return 'daytime'
        elif 18 <= hour < 23:
            return 'evening'
        else:
            return 'night'
    
    def _get_period_modifier(self, period):
        """
        返回不同时段的转移概率修正因子
        
        Parameters:
        -----------
        period : str
            时段名称
            
        Returns:
        --------
        modifiers : dict
            {state_name: multiplier}
        """
        modifiers = {
            'morning': {
                'Gaming_Heavy': 0.3,      # 早晨不太玩游戏
                'Social_Browsing': 1.5,   # 早晨刷社交
                'Reading_Dark': 1.2
            },
            'daytime': {
                'Navigation_Outdoor': 1.5,# 白天可能导航
                'Call_Active': 1.3,
                'Gaming_Heavy': 0.5
            },
            'evening': {
                'Video_Streaming': 1.5,   # 晚上看视频
                'Gaming_Heavy': 1.8,      # 晚上玩游戏
                'Idle': 0.5
            },
            'night': {
                'Idle': 2.0,              # 夜间待机为主
                'Gaming_Heavy': 0.2,
                'Video_Streaming': 0.5,
                'Navigation_Outdoor': 0.1
            }
        }
        return modifiers.get(period, {})
    
    def step(self, dt, global_time=None):
        """
        时间推进，考虑时段因素
        
        Parameters:
        -----------
        dt : float
            时间步长 (秒)
        global_time : float, optional
            全局时间 (秒)，用于确定一天中的时段
            
        Returns:
        --------
        current_state : str
            当前状态
        state_changed : bool
            是否发生状态切换
        """
        self.time_in_state += dt
        state_changed = False
        
        if self.time_in_state >= self.state_end_time:
            # 获取基础转移概率
            base_probs = self.P[self.current_state_idx].copy()
            
            # 根据时段修正转移概率
            if global_time is not None:
                period = self._get_time_period(global_time)
                modifiers = self._get_period_modifier(period)
                
                for state_name, modifier in modifiers.items():
                    if state_name in self.state_to_idx:
                        idx = self.state_to_idx[state_name]
                        base_probs[idx] *= modifier
                
                # 重新归一化
                base_probs = base_probs / base_probs.sum()
            
            # 采样下一状态
            next_state_idx = np.random.choice(self.n_states, p=base_probs)
            
            self.current_state_idx = next_state_idx
            self.time_in_state = 0.0
            mean_duration = self.durations[self.states[self.current_state_idx]]
            self.state_end_time = np.random.exponential(mean_duration)
            state_changed = True
            
        return self.states[self.current_state_idx], state_changed
