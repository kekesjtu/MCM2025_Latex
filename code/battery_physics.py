import numpy as np

class LiIonBattery:
    def __init__(self, 
                 C_nom_mAh=5000.0, 
                 R_ref=0.05, 
                 m_Cp=70.0, 
                 hA=0.22, 
                 T_env=298.15):
        """
        初始化锂离子电池物理参数
        """
        # --- 基本容量 ---
        self.C_nom_As = C_nom_mAh * 3.6
        self.V_cutoff = 2.75
        
        # --- 热模型参数 ---
        self.m_Cp = m_Cp              # J/K
        self.hA = hA                  # W/K
        self.T_env = T_env            # K
        
        # --- 内阻参数 (基于文献校准) ---
        self.R_ref = R_ref
        
        # [Ref: Jaguemont et al., 2016] 
        # 典型的锂离子电池内阻活化能 Ea 约为 0.35 eV ~ 0.5 eV
        self.E_a_R = 0.35 * 1.602e-19 # J (Activation Energy)
        self.k_B = 1.38e-23           # J/K (Boltzmann constant)
        self.T_ref_R = 298.15         # K (25°C)

        # --- 老化参数 (SOH) ---
        self.T_ref_SOH = 298.15       # K (25°C)
        self.R_gas = 8.314
        self.alpha_cal = 1.5e-10
        self.E_a_cal = 22400.0
        self.beta_cyc = 3e-5
        self.E_a_cyc = 30000.0
        
        # --- 温度相关库仑效率参数 ---
        # η(T) = { 1 - α_e(T_ref - T), if T < T_ref
        #          1,                   if T >= T_ref }
        # α_e ≈ 0.015 K^-1，表示每10K温度下降约15%的容量减少
        self.alpha_eta = 0.015  # K^-1
        self.T_ref_eta = 298.15  # K (25°C)

    def get_ocv(self, soc):
        """
        计算开路电压 (OCV)
        
        该模型基于 Chen & Rincon-Mora 的经验公式，该公式在电池建模领域被广泛引用，
        能够准确捕捉锂离子电池在 SOC < 20% 时的电压指数衰减特性。
        
        文献来源 (Source):
        -----------------
        Chen, M., & Rincon-Mora, G. A. (2006). 
        "Accurate electrical battery model capable of predicting runtime and IV performance." 
        IEEE Transactions on Energy Conversion, 21(2), 504-511.
        --> 见该论文 Equation (1) 及其参数拟合结果。
        
        公式形式:
        V_oc(SOC) = K0 * exp(-K1 * SOC) + K2 + K3 * SOC + K4 * SOC^2 + K5 * SOC^3
        """
        # 限制 SOC 范围防止数值计算越界
        z = np.clip(soc, 0.001, 0.999)
        
        # --- 系数 (来源于论文中对典型的 Li-Polymer 电池的拟合) ---
        # 指数项系数 (负责模拟 SOC < 0.1 时的电压骤降 "Toe" 区域)
        K0 = -1.031
        K1 = 35.0
        
        # 多项式项系数 (负责模拟线性区和满充附近的饱和区)
        K2 = 3.685   # 基础电压截距
        K3 = 0.2156
        K4 = -0.1178
        K5 = 0.3201
        
        # --- 计算 OCV ---
        # Term 1: 指数部分 (负值，随着 SOC 增加迅速衰减为 0)
        term_exp = K0 * np.exp(-K1 * z)
        
        # Term 2: 多项式部分
        term_poly = K2 + (K3 * z) + (K4 * z**2) + (K5 * z**3)
        
        v_oc = term_exp + term_poly
        
        v_oc = np.clip(v_oc, 2.7, 5.0)
        
        return v_oc

    def get_internal_resistance(self, soc, T_bat):
        """
        计算瞬时内阻 R_int(SOC, T)
        
        文献来源 (Sources):
        -------------------
        1. [SOC Dependency]: Chen, M., & Rincon-Mora, G. A. (2006). 
           "Accurate electrical battery model capable of predicting runtime and IV performance."
           IEEE Transactions on Energy Conversion, 21(2), 504-511.
           --> 见该论文 Equation (5) 和 Table I。
           --> 结论: R_series 随 SOC 降低呈指数上升 (K1 * exp(-K2 * SOC) + K3)。
           
        2. [Temperature Dependency]: Jaguemont, J., et al. (2016).
           "A comprehensive review of low-temperature heating methods for lithium-ion batteries."
           IEEE Transactions on Vehicular Technology.
           --> 确认了 Arrhenius 定律在宽温域下的适用性。
        """
        z = np.clip(soc, 0.0, 1.0)
        
        # 1. 温度因子 (Arrhenius Law)
        # [Ref: Jaguemont (2016), Eq 1-3]
        # T_ref = 298.15K, Ea/kB approx 4057 K
        exponent = (self.E_a_R / self.k_B) * (1.0/T_bat - 1.0/self.T_ref_R)
        R_temp_factor = np.exp(exponent)
        
        # 2. SOC 因子 (Chen & Rincon-Mora Model)
        # 原始文献参数针对聚合物锂电池: R_series = 0.1562*exp(-24.37*SOC) + 0.07446
        # 我们将其归一化为无量纲因子 (Multiplier)，以适配当前的 R_ref (0.05 Ohm)。
        #
        # 行为特征:
        # - SOC > 0.2: 因子接近 1.0 (平坦区)
        # - SOC < 0.2: 因子急剧上升 (指数区)，模拟扩散极化(Diffusional Polarization)
        
        # 归一化参数 derived from Chen (2006) Table I:
        # Ratio of (Rise_Amplitude / Base_R) approx 2.0
        # Decay constant approx 24.0
        
        k_amplitude = 2.0   # 低电量时内阻增加的倍率幅度
        k_decay = 24.0      # 控制上升曲线的陡峭程度
        
        # 公式: f(SOC) = 1 + A * exp(-B * SOC)
        R_soc_factor = 1.0 + k_amplitude * np.exp(-k_decay * z)
        
        # 综合内阻
        return self.R_ref * R_temp_factor * R_soc_factor
    
    def get_coulombic_efficiency(self, T):
        """
        计算温度相关的库仑效率 η(T)
        
        低温下由于极化增加，导致充放电效率下降。
        
        公式:
        η(T) = { 1 - α_e(T_ref - T), if T < T_ref
                 1,                   if T >= T_ref }
        
        Parameters:
        -----------
        T : float
            电池温度 (K)
            
        Returns:
        --------
        eta : float
            库仑效率 (0 < η <= 1)
        """
        if T < self.T_ref_eta:
            eta = 1.0 - self.alpha_eta * (self.T_ref_eta - T)
            return max(eta, 0.01)  # 限制最小效率为 1%
        else:
            return 1.0

    def compute_derivatives(self, t, state, P_load):
        """
        计算状态变量的时间导数
        
        热模型说明:
        ----------
        总产热 = 电池内阻产热 + 其他组件产热
        Q_gen = I²R_int + η_th * P_other
        
        其中:
        - I²R_int: 电池内阻的焦耳热
        - η_th ≈ 0.9: 热转换效率（90%的电力转化为热量）
        - P_other: 其他组件（SoC、屏幕等）的功耗
        
        物理依据:
        数字电路中，大部分电能最终通过开关损耗和电阻发热转化为热量。
        """
        soc, T_bat, soh = state
        R_now = self.get_internal_resistance(soc, T_bat)
        V_oc = self.get_ocv(soc)
        delta = V_oc**2 - 4 * R_now * P_load

        I_now = (V_oc - np.sqrt(delta)) / (2 * R_now)
        V_term = V_oc - I_now * R_now
        
        # 应用温度相关的库仑效率
        eta_T = self.get_coulombic_efficiency(T_bat)
        # 有效容量 = 标称容量 × SOH × η(T)
        C_eff = self.C_nom_As * soh * eta_T
        dSOC_dt = -I_now / C_eff
        
        # ===== 改进的热模型 =====
        # 电池内阻的焦耳热
        Q_battery = (I_now**2) * R_now
        
        # 其他组件产热 (SoC、屏幕、网络等)
        # P_battery = V_term * I_now (电池输出功率)
        # P_other = P_load - 电池内部损耗 ≈ P_load (近似)
        # 实际上，从电池角度看，所有消耗的功率最终都转化为热量
        eta_thermal = 0.9  # 热转换效率 90%
        P_other = P_load - Q_battery  # 非内阻损耗的功率
        Q_components = eta_thermal * P_other
        
        # 总产热
        Q_gen = Q_battery + Q_components
        
        # 散热
        Q_diss = self.hA * (T_bat - self.T_env)
        dT_dt = (Q_gen - Q_diss) / self.m_Cp
        
        term_cal = self.alpha_cal * np.exp(-self.E_a_cal / self.R_gas * (1/T_bat - 1/self.T_ref_SOH))
        term_cyc = self.beta_cyc * (np.abs(I_now)/3600.0) * np.exp(-self.E_a_cyc / self.R_gas  * (1/T_bat - 1/self.T_ref_SOH))
        dSOH_dt = -(term_cal + term_cyc)
        
        if delta < 0:
            return np.array([dSOC_dt, dT_dt, dSOH_dt]), I_now, V_term, False
        
        if V_term < self.V_cutoff:
            return np.array([dSOC_dt, dT_dt, dSOH_dt]), I_now, V_term, False
        
        return np.array([dSOC_dt, dT_dt, dSOH_dt]), I_now, V_term, True