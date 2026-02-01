import numpy as np

class LiIonBattery:
    def __init__(self, 
                 C_nom_mAh=5000.0, 
                 R_ref=0.05, 
                 m_Cp=70.0, 
                 hA=0.05, 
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
        self.R_gas = 8.314
        self.alpha_cal = 1.5e-3 / 3600.0
        self.E_a_cal = 22400.0
        self.beta_cyc = 5e-5
        self.E_a_cyc = 30.0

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

    def compute_derivatives(self, t, state, P_load):
        # ... (保持原有的微分方程逻辑不变) ...
        soc, T_bat, soh = state
        R_now = self.get_internal_resistance(soc, T_bat)
        V_oc = self.get_ocv(soc)
        delta = V_oc**2 - 4 * R_now * P_load

        I_now = (V_oc - np.sqrt(delta)) / (2 * R_now)
        V_term = V_oc - I_now * R_now  
        dSOC_dt = -I_now / (self.C_nom_As * soh)
        Q_gen = (I_now**2) * R_now
        Q_diss = self.hA * (T_bat - self.T_env)
        dT_dt = (Q_gen - Q_diss) / self.m_Cp
        
        term_cal = self.alpha_cal * np.exp(-self.E_a_cal / (self.R_gas * T_bat))
        term_cyc = self.beta_cyc * (np.abs(I_now)/3600.0) * np.exp(-self.E_a_cyc / (self.R_gas * T_bat))
        dSOH_dt = -(term_cal + term_cyc)
        
        if delta < 0:
            return np.array([dSOC_dt, dT_dt, dSOH_dt]), I_now, V_term, False
        
        if V_term < self.V_cutoff:
            return np.array([dSOC_dt, dT_dt, dSOH_dt]), I_now, V_term, False
        
        return np.array([dSOC_dt, dT_dt, dSOH_dt]), I_now, V_term, True