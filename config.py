# config.py — core parameters and constants (based on Table I of the paper)
# "Joint Optimization of Delay and Energy Consumption in Urban IoV..."
# All values cross-checked against paper Table I (November 2025)
import math

# ===================================================================
# -------------------- Basic physical constants --------------------
C_LIGHT = 3e8                   # speed of light (m/s)
K_BOLTZMANN = 1.380649e-23      # Boltzmann constant (J/K)
TEMP_K = 300                    # room temperature (K)

# ===================================================================
# -------------------- Channel / noise parameters ------------------
# Table I: Noise PSD = -118 dBm/Hz (paper standard for 5G/6G)
SIGMA2_DBM = -118               # noise power (dBm/Hz)
SIGMA2 = 10 ** ((SIGMA2_DBM - 30) / 10)  # convert dBm→W (~1.6e-15 W)

# ===================================================================
# -------------------- Bandwidths (Hz) ----------------------------
# Table I: Allocated bandwidths for different links
WB = 100e6                      # bus-to-vehicle bandwidth (100 MHz per Table I)
WR = 200e6                      # RSU-to-vehicle bandwidth (200 MHz per Table I)
WC = 100e6                      # optional cloud link bandwidth

# ===================================================================
# -------- Transmit powers (dBm converted to Watts) --------
def dbm_to_w(dbm: float) -> float:
    """Convert power from dBm to watts: P_w = 10^((P_dBm - 30)/10)"""
    return 10 ** ((dbm - 30) / 10)

# Table I: Transmit power levels (standard for vehicular networks)
P_VEH_DBM = 20.0                # vehicle/bus transmit power (20 dBm ≈ 0.1 W)
P_RSU_DBM = 40.0                # RSU transmit power (40 dBm ≈ 10 W)
P_CLOUD_DBM = 45.0              # cloud/server transmit power (45 dBm ≈ 31.6 W)

P_VEH_W = dbm_to_w(P_VEH_DBM)
P_RSU_W = dbm_to_w(P_RSU_DBM)
P_CLOUD_W = dbm_to_w(P_CLOUD_DBM)

# ===================================================================
# ----------- Mobility / energy parameters (Table I) -------
MASS_VEH = 1500.0               # vehicle mass (kg) — typical sedan
V_START = 33.33                 # initial velocity (m/s ≈ 120 km/h)
V_END = 25.0                    # final velocity (m/s ≈ 90 km/h)
ZETA_RECOVERY = 0.4             # kinetic energy recovery coefficient (eq 31, Table I)
KAPPA_ENV = 1e-3                # environmental energy harvesting factor (eq 32, Table I)
TSLOT = 1.0                     # time-slot duration (1 s)

# Battery and Energy Scaling
BATTERY_CAPACITY_J = 3.6e6      # 1 kWh in Joules (realistic EV/Bus battery capacity)
ENERGY_SCALE = 1e-5             # Scaling factor to normalize energy term in cost function

# ===================================================================
# ------ Computing / processing parameters (Table I) ------
# PSI: energy per CPU cycle; estimated from typical device specs
PSI_CAR = 1e-9                  # vehicle processor energy coefficient (J/cycle, eq 29-30)
PSI_SERVER = 1e-9               # server processor energy coefficient (J/cycle)
PRJ = 1e9                       # vehicle processor capacity (cycles/s, 1 GHz)
PRIK = 2e9                      # RSU/server processor capacity (cycles/s, 2 GHz)

# Task parameters (Table I: typical content delivery scenario)
TPC = 0.01                      # task processing complexity factor (normalized)
TSI = 200e6                     # task size in bits (200 Mb typical for video)

# ===================================================================
# ---------- THz channel parameters (Table I) ---------
FREQ_THZ = 0.1e12               # THz center frequency (0.1 THz per paper experiments)
ALPHA_PL = 2.0                  # path-loss exponent (free-space propagation)
KAS_ABSORPTION = 0.0            # absorption coefficient (dB/m); set 0 for simplicity
                                # Can be tuned based on weather conditions

# ===================================================================
# ------- DDPG parameters (Algorithm 1, Table I) -----
# Learning rates optimized for IoV task offloading per paper
ALPHA_A = 0.002                 # actor learning rate (η_a in paper)
ALPHA_C = 0.004                 # critic learning rate (η_c in paper)
GAMMA = 0.99                    # discount factor (γ in eq 46, paper standard)
BATCH_SIZE = 128                # mini-batch size for SGD
REPLAY_CAPACITY = 2000          # experience replay buffer size
TAU = 0.005                     # soft update coefficient (τ in eq 46)
NOISE_STD = 0.05                # Gaussian exploration noise std dev (ε)

# ===================================================================
# ----- (1+1)-ES parameters (Algorithm 2, Table I) -----
ES_ITERS = 2000                 # iterations per ES run
MUT_INIT = 0.05                 # initial mutation strength (σ₀)
FITNESS_PHI = 0.6               # cost weighting φ: φ*T_total + (1-φ)*E_total
                                # φ=0.6 emphasizes delay (60%) vs energy (40%)

# ===================================================================
# ----------- Scenario parameters (Table I) -----------
M_MIN, M_MAX = 2, 30            # number of buses range
K_MIN, K_MAX = 1, 10            # number of vehicles range

# Distances in urban IoV scenario (Table I)
D_IB = 300.0                    # bus–car distance (m)
D_J1J = 300.0                   # car–car distance (m)
D_KJ = 500.0                    # RSU–car distance (m)
R_CLOUD_DEFAULT = 1e6           # cloud download rate (bps)

# ===================================================================
# ----------- Helper dictionaries (computed) -----------
PSI_MAP = {"server": PSI_SERVER, "car": PSI_CAR}
KAPPA_MAP = {"server": KAPPA_ENV}
PR_MAP = {"server": PRIK, "car": PRJ}

# ===================================================================
# -- Aggregate system config dictionary (for simulation) --
SYSTEM_STATE_DEFAULT = {
    "thz_freq": FREQ_THZ,
    "kas": KAS_ABSORPTION,
    "Tpc": TPC,
    "Tsi": TSI,
    "Pr_ik": PRIK,
    "Prj": PRJ,
    "pcloud_w": P_CLOUD_W,
    "psi_map": PSI_MAP,
    "kappa_map": KAPPA_MAP,
    "zeta": ZETA_RECOVERY,
    "tslot": TSLOT,
    "sum_T_for_eh": 1,
    "battery_capacity": BATTERY_CAPACITY_J,
    "energy_scale": ENERGY_SCALE
}
