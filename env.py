# env.py — enhanced MiniEnv implementing realistic DPS (Subproblem P1.1)
# Implements power-splitting and energy harvesting following eqs (8), (18), (31)-(34)
import numpy as np
from utils import sinr_linear, rate_with_power_splitting, cost_total, channel_gain_thz
from config import WB, WR, P_VEH_W, SIGMA2, SYSTEM_STATE_DEFAULT, FITNESS_PHI, BATTERY_CAPACITY_J
class MiniEnv:
    """
    Simplified DPS environment implementing cooperative communication & energy harvesting.
    
    Each vehicle chooses a power-splitting ratio ρ_i ∈ [0,1] to balance:
    - Information rate (higher (1-ρ) → higher throughput)
    - Energy harvesting (higher ρ → more harvested energy)
    
    State: normalized battery levels [0, 1]
    Action: power-splitting ratios [0, 1]^num_vehicles
    Reward: -Cost per eq (35): -(φ*T_total + (1-φ)*E_total)
    
    References: eqs (8), (18), (31)-(34), (39), (42)
    """
    def __init__(self, num_vehicles=30, phi=FITNESS_PHI):
        """
        Initialize MiniEnv.
        
        Args:
            num_vehicles: number of cooperative vehicles (N)
            phi: cost weighting factor (0 ≤ φ ≤ 1); φ→0 favors energy, φ→1 favors delay
        """
        self.num_vehicles = num_vehicles
        self.phi = phi
        
        # Battery state (normalized)
        self.batt = np.ones(num_vehicles) * 0.5
        
        # Vehicle positions (static for this version; can be extended to mobility model)
        self.positions = np.random.rand(num_vehicles, 2) * 100.0  # (x, y) in [0, 100]²
        
        # Channel model parameters
        self.freq_thz = 0.1e12  # 0.1 THz
        self.kas = 0.0  # absorption coefficient
        
        # Energy harvesting parameters
        self.mass = 1500.0  # vehicle mass (kg)
        self.zeta = 0.4  # kinetic energy recovery coefficient (eq 31)
        self.kappa = 1e-3  # environmental energy harvesting factor (eq 32)
        self.tslot = 1.0  # time-slot (s)
        self.p_tx = P_VEH_W  # transmit power (0.1 W from config)
        
        # Mobility (constant velocity for simplicity)
        self.vs = 15.0  # start velocity (m/s)
        self.ve = 10.0  # end velocity (m/s)

    def state(self):
        """Return normalized battery state vector [0,1]^num_vehicles."""
        return self.batt.copy()

    def step(self, action_power_splits):
        """
        Execute one environment step.
        
        Args:
            action_power_splits: np.array of ρ_i ∈ [0,1], shape (num_vehicles,)
                                  ρ_i = fraction of power allocated to energy harvesting
        
        Returns:
            (state, reward, done, info):
                - state: normalized battery levels after this step
                - reward: -Cost = -[φ*T_total + (1-φ)*E_total] per eq (35)
                - done: False (episode control handled externally)
                - info: dict with metrics (throughput_bps, energy_tx, energy_harvest, battery)
        """
        action_power_splits = np.clip(action_power_splits, 0.0, 1.0)
        
        # Build a synthetic task for cost computation (one task per vehicle)
        tasks = []
        total_rate = 0.0
        total_energy_tx = 0.0
        total_energy_harvest = 0.0
        
        for i, rho in enumerate(action_power_splits):
            rho = float(rho)
            
            # --- Compute wireless rate under power-splitting ---
            # eq (18): R = W * log₂(1 + (1-ρ)*γ)
            # effective transmit power for information signal
            p_info = self.p_tx * (1.0 - rho)
            
            # Simple SINR computation (no interference for now)
            # Distance-based channel gain using THz model
            # Assume communication to a distant base station (RSU)
            d_to_rsu = 50.0  # meters (typical v2i distance)
            g_ch = channel_gain_thz(self.freq_thz, d_to_rsu, self.kas)
            gamma = sinr_linear(p_info, g_ch, sigma2=SIGMA2)
            
            # Achievable rate
            r_i = rate_with_power_splitting(WB, gamma, rho)
            total_rate += r_i
            
            # --- Energy consumption & harvesting ---
            # Transmit-side energy consumption (eq 25-26 style)
            e_tx = self.p_tx * self.tslot
            total_energy_tx += e_tx
            
            # Harvested energy (eq 31 + 32 + 33)
            # E_kr = ζ * m * (v_s² - v_e²) / 2 (kinetic recovery)
            e_kr = self.zeta * self.mass * (self.vs ** 2 - self.ve ** 2) / 2.0
            # E_ee = κ * t (environmental harvest)
            e_ee = self.kappa * self.tslot
            e_eh = e_kr + e_ee
            total_energy_harvest += e_eh
            
            # Battery update (realistic capacity model)
            # Gain energy from harvesting, lose energy from transmission
            # Normalize by battery capacity in Joules
            
            delta = (rho * e_eh - (1.0 - rho) * e_tx) / BATTERY_CAPACITY_J
            self.batt[i] = np.clip(self.batt[i] + delta, 0.0, 1.0)
            
            # Build task dict for cost calculation (synthetic task)
            task = {
                'Tpc': SYSTEM_STATE_DEFAULT.get('Tpc', 0.01),
                'Tsi': SYSTEM_STATE_DEFAULT.get('Tsi', 200e6),
                'Sb': 0.33, 'Sc': 0.33, 'Sr': 0.34,  # equal split
                'w': 1,  # assume cached/local
                'R_jik': r_i, 'R_ib': r_i, 'R_j1j': r_i, 'R_kj': r_i,
                'R_cloud': 1e6,
                'Pr_ik': 2e9, 'Prj': 1e9,
                'pj_w': P_VEH_W,
                'mass': self.mass, 'vs': self.vs, 've': self.ve,
                'server_id': 'server', 'car_id': 'car'
            }
            tasks.append(task)
        
        # Compute cost per paper eq (35)
        system_state = dict(SYSTEM_STATE_DEFAULT)
        total_delay, total_energy, cost = cost_total(self.phi, tasks, system_state)
        
        # Reward: negative of cost (we want to minimize cost = maximize -cost)
        reward = float(-cost)
        
        # Info dict for logging
        info = {
            'throughput_bps': total_rate,
            'energy_tx': total_energy_tx,
            'energy_harvest': total_energy_harvest,
            'battery': self.batt.copy(),
            'total_delay': total_delay,
            'total_energy': total_energy,
            'cost': cost,
        }
        
        done = False  # episodic control handled externally in run_experiment.py
        return self.state(), reward, done, info
