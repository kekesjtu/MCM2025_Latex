"""
power_models.py - 功耗计算模型
=============================================

实现智能手机各组件的功耗计算模型：
- SoC (CPU/GPU): 动态功耗 + 温度漏电
- 显示屏: OLED 功耗模型
- 网络: WiFi + 蜂窝网络（考虑信号强度）
- 其他: GPS, 音频等

作者: MCM2026 Team
更新: 2026-01-31
"""

import numpy as np


# ==========================================
# 高级功耗模型
# ==========================================

class AdvancedPowerModel:
    """
    多组件功耗模型
    
    组件：
    - SoC (CPU/GPU): 动态功耗 + 温度漏电
    - 显示屏: OLED 功耗（与亮度、像素内容相关）
    - 网络: WiFi/蜂窝（考虑信号强度影响）
    - GPS: 定位功耗
    - 音频: 解码和扬声器功耗
    """
    
    def __init__(self):
        # --- 1. SoC (CPU/GPU) 参数 ---
        self.P_soc_idle = 0.1         # 待机功耗 (W)
        self.P_soc_max = 4.5          # 满载动态功耗 (W)
        self.Leakage_ref = 0.2        # 25°C 时的漏电功耗 (W)
        self.Leakage_coef = 0.03      # 温度系数（每升高1°C，漏电增加3%）
        
        # --- 2. 屏幕参数 (OLED) ---
        self.P_disp_base = 0.1        # 驱动电路底噪 (W)
        self.P_disp_max = 2.0         # 最大亮度白屏功耗 (W)
        
        # --- 3. 网络参数 (4G/5G/WiFi) ---
        self.P_wifi_base = 0.05       # WiFi 基础功耗 (W)
        self.P_wifi_tx = 0.8          # WiFi 传输功耗 (W)
        self.P_cell_idle = 0.1        # 蜂窝网络待机 (W)
        self.P_cell_max = 2.5         # 蜂窝最大发射功率（信号差时） (W)
        
        # --- 4. 其他组件 ---
        self.P_gps = 0.4              # GPS 定位 (W)
        self.P_audio = 0.2            # 音频播放 (W)

    def calculate_soc_power(self, cpu_load, T_celsius):
        """
        计算 SoC (CPU/GPU) 功耗
        
        Parameters:
        -----------
        cpu_load : float
            CPU 负载 (0.0-1.0)
        T_celsius : float
            电池温度 (°C)
            
        Returns:
        --------
        p_soc : float
            SoC 功耗 (W)
        """
        # 动态功耗：DVFS 近似（电压频率双升，功耗呈 2.5 次方增长）
        p_dynamic = self.P_soc_max * (cpu_load ** 2.5)
        
        # 温度漏电：半导体漏电流随温度指数增长
        p_leakage = self.Leakage_ref * np.exp(
            self.Leakage_coef * (T_celsius - 25.0)
        )
        
        # 热节流保护 (Thermal Throttling)
        # 温度超过 45°C 时，系统强制降频
        throttle_factor = 1.0
        if T_celsius > 45.0:
            throttle_factor = max(0.5, 1.0 - 0.1 * (T_celsius - 45.0))
        
        return (p_dynamic * throttle_factor) + p_leakage
    
    def calculate_display_power(self, brightness, pixel_ratio):
        """
        计算显示屏功耗 (OLED)
        
        Parameters:
        -----------
        brightness : float
            屏幕亮度 (0.0-1.0)
        pixel_ratio : float
            点亮像素比例 (0.0-1.0)
            1.0 = 全白，0.2 = 黑暗模式
            
        Returns:
        --------
        p_screen : float
            屏幕功耗 (W)
        """
        return self.P_disp_base + (
            self.P_disp_max * brightness * pixel_ratio
        )
    
    def calculate_network_power(self, wifi_on, cellular_on, 
                                signal_bar, call_active=False):
        """
        计算网络功耗
        
        Parameters:
        -----------
        wifi_on : bool
            WiFi 是否开启
        cellular_on : bool
            蜂窝网络是否开启
        signal_bar : int
            信号强度 (1-4)，4 为最好
        call_active : bool
            是否正在通话
            
        Returns:
        --------
        p_net : float
            网络功耗 (W)
        """
        p_net = 0.0
        
        # WiFi 功耗
        if wifi_on:
            # 假设有持续数据传输
            p_net += self.P_wifi_base + self.P_wifi_tx * 0.5
        
        # 蜂窝网络功耗
        if cellular_on:
            # 信号越差，发射功率越大
            signal_penalty = 1.0 + (4 - signal_bar) * 0.5
            p_net += self.P_cell_idle + (0.2 * signal_penalty)
            
            # 通话时额外功耗
            if call_active:
                p_net += 1.0 * signal_penalty
        
        return p_net
    
    def calculate_power(self, t, state, scenario):
        """
        计算瞬时总功率
        
        Parameters:
        -----------
        t : float
            当前时间 (s)
        state : np.ndarray
            电池状态 [soc, T_bat(K), soh]
        scenario : dict
            场景配置字典
            
        Returns:
        --------
        power : float
            总功率 (W)
        """
        # 提取状态
        T_bat_K = state[1]
        T_celsius = T_bat_K - 273.15
        
        # 1. SoC 功耗
        cpu_load = scenario.get('cpu_load', 0.0)
        p_soc = self.calculate_soc_power(cpu_load, T_celsius)
        
        # 2. 显示屏功耗
        brightness = scenario.get('brightness', 0.0)
        pixel_ratio = scenario.get('pixel_ratio', 0.8)
        p_screen = self.calculate_display_power(brightness, pixel_ratio)
        
        # 3. 网络功耗
        wifi_on = scenario.get('wifi', False)
        cellular_on = scenario.get('cellular', True)
        signal_bar = scenario.get('signal_bar', 4)
        call_active = scenario.get('call_active', False)
        p_net = self.calculate_network_power(
            wifi_on, cellular_on, signal_bar, call_active
        )
        
        # 4. 其他组件
        p_gps = self.P_gps if scenario.get('gps', False) else 0.0
        p_audio = self.P_audio if scenario.get('audio', False) else 0.0
        
        # 总功耗 = 基础 + 各组件
        return self.P_soc_idle + p_soc + p_screen + p_net + p_gps + p_audio


# ==========================================
# 便捷接口函数
# ==========================================

def get_dynamic_power(t, state, scenario_name):
    """
    获取动态功率（对外接口）
    
    Parameters:
    -----------
    t : float
        时间 (s)
    state : np.ndarray
        电池状态
    scenario_name : str
        场景名称
        
    Returns:
    --------
    power : float
        功率 (W)
    """
    from scenarios import SCENARIOS
    
    model = AdvancedPowerModel()
    cfg = SCENARIOS.get(scenario_name, SCENARIOS['Idle'])
    return model.calculate_power(t, state, cfg)


def estimate_scenario_power(scenario_name):
    """
    估算场景功率（使用标准状态）
    
    Parameters:
    -----------
    scenario_name : str
        场景名称
        
    Returns:
    --------
    power : float
        估算功率 (W)
    """
    from scenarios import SCENARIOS
    
    model = AdvancedPowerModel()
    # 标准状态: SOC=50%, T=25°C, SOH=100%
    state = np.array([0.5, 298.15, 1.0])
    cfg = SCENARIOS.get(scenario_name, SCENARIOS['Idle'])
    
    return model.calculate_power(0, state, cfg)


def compare_scenarios(scenario_names):
    """
    对比多个场景的功耗
    
    Parameters:
    -----------
    scenario_names : list of str
        场景名称列表
        
    Returns:
    --------
    comparison : dict
        {scenario_name: power}
    """
    return {
        name: estimate_scenario_power(name) 
        for name in scenario_names
    }
