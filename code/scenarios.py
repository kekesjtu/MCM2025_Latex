"""
scenarios.py - 使用场景配置模块
=============================================

定义各种智能手机使用场景的参数配置。

场景参数:
---------
- cpu_load: CPU 负载 (0.0-1.0)
- brightness: 屏幕亮度 (0.0-1.0)
- pixel_ratio: 点亮像素比例 (0.0-1.0)，用于 OLED 屏幕
- wifi: 是否使用 WiFi
- cellular: 是否使用蜂窝网络
- signal_bar: 信号强度 (1-4)，4 为最好
- gps: 是否使用 GPS
- audio: 是否播放音频
- call_active: 是否正在通话

作者: MCM2026 Team
更新: 2026-01-31
"""

# ==========================================
# 场景配置字典
# ==========================================

SCENARIOS = {
    # ===== 低功耗场景 =====
    
    'Idle': {
        """待机：最低功耗状态"""
        'cpu_load': 0.02,
        'brightness': 0.0,
        'pixel_ratio': 0.0,
        'wifi': False,
        'cellular': True,
        'signal_bar': 4,
        'gps': False,
        'audio': False
    },
    
    'Reading_Dark': {
        """夜间阅读：黑暗模式，低功耗"""
        'cpu_load': 0.1,
        'brightness': 0.3,
        'pixel_ratio': 0.2,  # 黑暗模式省电
        'wifi': False,
        'cellular': True,
        'signal_bar': 4,
        'gps': False,
        'audio': False
    },
    
    # ===== 中等功耗场景 =====
    
    'Social_Browsing': {
        """社交/浏览：中等功耗"""
        'cpu_load': 0.25,
        'brightness': 0.5,
        'pixel_ratio': 0.6,
        'wifi': True,
        'cellular': False,
        'signal_bar': 4,
        'gps': False,
        'audio': False
    },
    
    'Call_Active': {
        """通话：网络+音频"""
        'cpu_load': 0.15,
        'brightness': 0.3,
        'pixel_ratio': 0.5,
        'wifi': False,
        'cellular': True,
        'signal_bar': 3,
        'gps': False,
        'audio': True,
        'call_active': True
    },
    
    'Video_Streaming': {
        """视频流媒体：解码+屏幕"""
        'cpu_load': 0.35,
        'brightness': 0.6,
        'pixel_ratio': 0.85,
        'wifi': True,
        'cellular': False,
        'signal_bar': 4,
        'gps': False,
        'audio': True
    },
    
    # ===== 高功耗场景 =====
    
    'Gaming_Heavy': {
        """游戏：高CPU，发热严重 → 触发漏电增加"""
        'cpu_load': 0.9,
        'brightness': 0.8,
        'pixel_ratio': 0.9,
        'wifi': True,
        'cellular': False,
        'signal_bar': 4,
        'gps': False,
        'audio': True
    },
    
    'Navigation_Outdoor': {
        """户外导航：高亮，GPS，信号可能不好"""
        'cpu_load': 0.4,
        'brightness': 1.0,
        'pixel_ratio': 0.7,
        'wifi': False,
        'cellular': True,
        'signal_bar': 2,  # 信号一般
        'gps': True,
        'audio': True
    },
    
    # ===== 特殊场景 =====
    
    'Video_WeakSignal': {
        """弱网视频流：信号差导致功耗激增"""
        'cpu_load': 0.3,
        'brightness': 0.6,
        'pixel_ratio': 0.9,
        'wifi': False,
        'cellular': True,
        'signal_bar': 1,  # 信号极差
        'gps': False,
        'audio': True
    }
}


# ==========================================
# 场景分组
# ==========================================

SCENARIO_GROUPS = {
    'low_power': ['Idle', 'Reading_Dark'],
    'medium_power': ['Social_Browsing', 'Call_Active', 'Video_Streaming'],
    'high_power': ['Gaming_Heavy', 'Navigation_Outdoor'],
    'special': ['Video_WeakSignal']
}


# ==========================================
# 辅助函数
# ==========================================

def get_scenario_power_estimate(scenario_name, power_model=None):
    """
    估算场景的功耗水平（简化计算）
    
    Parameters:
    -----------
    scenario_name : str
        场景名称
    power_model : AdvancedPowerModel, optional
        功耗模型实例
        
    Returns:
    --------
    power : float
        估算功率 (W)
    """
    if power_model is None:
        # 导入放在函数内部避免循环依赖
        from power_models import AdvancedPowerModel
        power_model = AdvancedPowerModel()
    
    import numpy as np
    dummy_state = np.array([0.5, 298.15, 1.0])  # 50% SOC, 25°C
    cfg = SCENARIOS.get(scenario_name, SCENARIOS['Idle'])
    
    return power_model.calculate_power(0, dummy_state, cfg)


def list_all_scenarios():
    """列出所有场景名称"""
    return list(SCENARIOS.keys())


def get_scenario_description(scenario_name):
    """获取场景描述"""
    descriptions = {
        'Idle': '待机模式 - 最低功耗',
        'Reading_Dark': '夜间阅读 - 黑暗模式',
        'Social_Browsing': '社交浏览 - 中等功耗',
        'Call_Active': '语音通话 - 网络+音频',
        'Video_Streaming': '视频流媒体 - 解码+屏幕',
        'Gaming_Heavy': '重度游戏 - 高性能模式',
        'Navigation_Outdoor': '户外导航 - GPS+高亮屏幕',
        'Video_WeakSignal': '弱信号视频 - 功耗激增'
    }
    return descriptions.get(scenario_name, '未知场景')
