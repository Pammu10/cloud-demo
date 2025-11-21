# iov_sim/utils.py
# Exact formulas implemented from:
# Liang et al., "Joint Optimization of Delay and Energy Consumption in Urban IoV..."
# See equations referenced inline in docstrings / comments. 

import numpy as np
from math import log2, log10

# Use centralized constants from config.py to avoid duplication and drift.
from config import (C_LIGHT, SIGMA2, P_VEH_W, P_RSU_W, PSI_CAR, FREQ_THZ, ALPHA_PL as CONFIG_ALPHA_PL,)

# local tunables
SIGMA2_SP = 1e-9      # signal processing noise power (placeholder; used in eq (17))
CG0 = 1.0             # channel gain at ref distance (tunable)

PSI_DEFAULT = PSI_CAR

# -------------------------------------------------------------------------
# Physical channel / THz path-loss / channel gain
# eq (10) PL(f,d) = PLep + PLas
def path_loss_db(f_hz, d_m, kas, vc=C_LIGHT):
    """
    f_hz: frequency in Hz (e.g., 0.1e12 for 0.1 THz)
    d_m: distance in meters
    kas: absorption coefficient (per meter)
    Returns path loss in dB per eq (10).
    """
    # PL_ep term: 20*log10(4 * pi * f * d / vc)
    pl_ep = 20.0 * log10((4.0 * np.pi * f_hz * d_m) / vc + 1e-12)
    # PL_as term: 10 * kas(f)*d * log10(e)  (log10(e) = 1/log(10))
    pl_as = 10.0 * kas * d_m * (np.log10(np.e))
    return pl_ep + pl_as

def channel_gain_from_pl_db(pl_db):
    """
    Convert path loss in dB to linear channel gain (eq (11) and the description).
    The paper uses gain = sqrt(1 / PL) where PL is linear power ratio.
    We'll convert pl_db -> linear PL_lin = 10^(pl_db/10) and return sqrt(1/PL_lin).
    """
    pl_lin = 10 ** (pl_db / 10.0)
    return np.sqrt(1.0 / (pl_lin + 1e-18))

def channel_gain_thz(f_hz, d_m, kas=0.0, cg0=CG0, alpha_pl=CONFIG_ALPHA_PL):
    """
    Combined channel gain function based on eq (10),(11) and (7).
    cg0 and alpha_pl provide scaling similar to cg0 * ϑ^2 * d^{-alpha_pl} if preferred.
    Fallback to path-loss-based expression for THz.
    """
    pl_db = path_loss_db(f_hz, d_m, kas)
    g = channel_gain_from_pl_db(pl_db)
    # optionally incorporate cg0 and path-loss exponent multiplicative term
    g = g * cg0 * (d_m ** (-alpha_pl) if d_m > 0 else cg0)
    return g

# -------------------------------------------------------------------------
# SINR and rate expressions
# eq (8) and eq (17) (+ eq (18) for power-splitting)
def sinr_linear(p_tx_w, channel_gain, interferers_power_and_gains=None, sigma2=SIGMA2, sigma2_sp=SIGMA2_SP):
    """
    Basic SINR = p*c / (sum_ph*gh + sigma2), optionally include processing noise sigma2_sp
    interferers_power_and_gains: list of tuples (p_h, g_h) or list of p*h values
    """
    if interferers_power_and_gains is None:
        interfer_total = 0.0
    else:
        # accept either list of (p,g) pairs or pre-multiplied floats
        if len(interferers_power_and_gains) == 0:
            interfer_total = 0.0
        else:
            first = interferers_power_and_gains[0]
            if isinstance(first, tuple) or isinstance(first, list):
                interfer_total = sum([p * g for (p, g) in interferers_power_and_gains])
            else:
                interfer_total = sum(interferers_power_and_gains)
    den = interfer_total + sigma2 + sigma2_sp
    return (p_tx_w * channel_gain) / (den + 1e-18)

def rate_with_power_splitting(W_hz, gamma_linear, rho):
    """
    eq (18): R = W * log2(1 + (1 - rho) * gamma)
    rho: power-splitting ratio used for EH (fraction to energy)
    """
    effective_snr = max(0.0, (1.0 - rho) * gamma_linear)
    return W_hz * log2(1.0 + effective_snr)

# generic Shannon rate (no PS)
def rate_shannon(W_hz, snr_linear):
    return W_hz * log2(1.0 + max(0.0, snr_linear))

# -------------------------------------------------------------------------
# Delay expressions (eqs. (19)-(24))
def delay_request_submission(Tpc, Tsi, R_jik):
    """eq (19): trp_{j,i/k}(ta) = Tpc * Tsi / Rj,i/k(t)"""
    return (Tpc * Tsi) / (R_jik + 1e-12)

def delay_recommendation_processing(Tpc, Tsi, Pr_ik):
    """eq (20): trs = Tpc * Tsi / Pri/k"""
    return (Tpc * Tsi) / (Pr_ik + 1e-12)

def delay_remote_cloud(Tsi, R_cloud_ik):
    """eq (21): tsdcloud = Tsi / Rcloud,i/k(t)"""
    return Tsi / (R_cloud_ik + 1e-12)

def delay_segments(Sb, Sc, Sr, Tsi, R_ib, R_j1j, R_kj):
    """
    eq (22): tdi = max{ Sb*Tsi/Ri,j + Sc*Tsi/Rj+1,j + Sr*Tsi/Rk,j }
    where Sb+Sc+Sr = 1
    """
    t_b = (Sb * Tsi) / (R_ib + 1e-12)
    t_c = (Sc * Tsi) / (R_j1j + 1e-12)
    t_r = (Sr * Tsi) / (R_kj + 1e-12)
    return max(t_b + t_c + t_r, 0.0)

def delay_local_merge(Tpc, Tsi, Prj):
    """eq (23): tmj = Tpc * Tsi / Prj"""
    return (Tpc * Tsi) / (Prj + 1e-12)

def total_delay(ttype_params):
    """
    Compute t_total per eq (24).
    ttype_params should be a dict with keys:
      trp: request submission delay
      trs: recommendation processing delay (only if w == 1)
      tsdcloud: remote cloud download delay (only if w == 0)
      tdi: download segments delay
      tmj: merge delay
      w: acceptance flag (0 or 1)
    """
    w = ttype_params.get("w", 0)
    trp = ttype_params["trp"]
    trsi = ttype_params.get("trsi", 0.0)
    tsdcloud = ttype_params.get("tsdcloud", 0.0)
    tdi = ttype_params.get("tdi", 0.0)
    tmj = ttype_params.get("tmj", 0.0)
    return trp + (w * trsi) + ((1 - w) * tsdcloud) + tdi + tmj

# -------------------------------------------------------------------------
# Energy expressions (eqs. (25)-(34))
def energy_request(pj_w, Tpc, Tsi, R_jik):
    """eq (25): Erp = pj * Tpc * Tsi / Rj,i/k(t)"""
    return pj_w * Tpc * Tsi / (R_jik + 1e-12)

def energy_download(pj_w, Sb, Sc, Sr, Tsi, R_ib, R_j1j, R_kj):
    """eq (26): Ed = pj * (Sb+Sc+Sr) * Tsi / R (but they express per-segment)"""
    # representing per-path energy; here we add energies proportional to time spent transmitting for each segment
    e_b = pj_w * (Sb * Tsi) / (R_ib + 1e-12)
    e_c = pj_w * (Sc * Tsi) / (R_j1j + 1e-12)
    e_r = pj_w * (Sr * Tsi) / (R_kj + 1e-12)
    return e_b + e_c + e_r

def energy_cloud(pcloud_w, Tsi, R_cloud_ik):
    """eq (27): Esd_cloud = pcloud * Tsi / Rcloud"""
    return pcloud_w * Tsi / (R_cloud_ik + 1e-12)

def energy_comm_total(Erp_val, Ed_val, Esd_cloud_val, w):
    """eq (28): Ecm = Erp + Ed + (1 - w) * Esd_cloud"""
    return Erp_val + Ed_val + ((1.0 - w) * Esd_cloud_val)

def energy_server_processing(psi, Pr_ik, Tpc, Tsi):
    """eq (29): Ers = psi(Pr) * 2 * Tpc * Tsi  (paper uses Ers = psi_i/k(Pri/k)^2 * Tpcta)"""
    # Paper: Ers_{i/k,j}(ta) = psi_{i/k} (Pri/k)^2 * Tpcta
    return psi * (Pr_ik ** 2) * (Tpc * Tsi)

def energy_local_merge(psi_j, Prj, Tsi, Tpc):
    """eq (30): Em = psi_j (Prj)^2 * Tsi * Tpc"""
    return psi_j * (Prj ** 2) * (Tpc * Tsi)

def energy_kinetic_recovery(zeta, mass, vs, ve):
    """eq (31): Ekr = zeta * m * (vs^2 - ve^2) / 2"""
    return zeta * mass * (vs ** 2 - ve ** 2) / 2.0

def energy_environmental_harvest(kappa, tslot):
    """eq (32): Eee = kappa * t"""
    return kappa * tslot

def energy_eh_integrated(Ekr_val, Eee_val):
    """eq (33): Eeh = Ekr + Eee"""
    return Ekr_val + Eee_val

def energy_total(Ecm_val, Ers_val, Em_val, sum_Eeh_over_T):
    """
    eq (34):
    Etotal = Ecm + w * Ers + Em - sum_t (Ekr + Eee)  (sum of Eeh over T)
    Note: sum_Eeh_over_T is the sum over the relevant time horizon of EH contributions.
    """
    return Ecm_val + Ers_val + Em_val - sum_Eeh_over_T

# -------------------------------------------------------------------------
# Top-level cost function helper matching P1 (eqs. (35),(59)):
def cost_total(phi, task_list, system_state):
    """
    Compute Cost = phi * total_delay + (1-phi) * total_energy
    task_list: list of dicts, each containing all task params (Tpc, Tsi, Sb,Sc,Sr, W allocations etc)
    system_state: dict with channel gains, transmit powers, processing capacities, EH params...
    Returns: (sum_delay, sum_energy, cost)
    """
    sum_delay = 0.0
    sum_energy = 0.0

    # Unpack system_state expectations (provide defaults)
    pcloud_w = system_state.get("pcloud_w", P_RSU_W)      # cloud transmit power
    psi_map = system_state.get("psi_map", {})             # mapping node -> psi chip param
    pr_map = system_state.get("pr_map", {})               # node -> processing capacity (Pri/k or Prj)
    kappa_map = system_state.get("kappa_map", {})         # node -> environmental EH factor
    zeta = system_state.get("zeta", 0.0)                  # kinetic energy recovery coefficient
    tslot = system_state.get("tslot", 1.0)                # time-slot length for EH
    sum_T_for_eh = system_state.get("sum_T_for_eh", 1)    # number of time slots over which EH summed

    for task in task_list:
        # Extract necessary fields (with reasonable defaults)
        Tpc = task.get("Tpc", 0.01)
        Tsi = task.get("Tsi", 1e6)
        Sb, Sc, Sr = task.get("Sb", 0.33), task.get("Sc", 0.33), task.get("Sr", 0.34)
        w_accept = task.get("w", 0)
        R_jik = task.get("R_jik", 1e6)
        R_ib = task.get("R_ib", 1e6)
        R_j1j = task.get("R_j1j", 1e6)
        R_kj = task.get("R_kj", 1e6)
        R_cloud = task.get("R_cloud", 1e6)
        Pr_ik = task.get("Pr_ik", pr_map.get(task.get("server_id"), 1e6))
        Prj = task.get("Prj", pr_map.get(task.get("car_id"), 1e6))
        pj_w = task.get("pj_w", P_VEH_W)
        mass = task.get("mass", 1500.0)
        vs = task.get("vs", 15.0)
        ve = task.get("ve", 10.0)
        kappa = kappa_map.get(task.get("server_id"), 0.0)
        psi_server = psi_map.get(task.get("server_id"), PSI_DEFAULT)
        psi_j = psi_map.get(task.get("car_id"), PSI_DEFAULT)

        # ---- delay computations ----
        trp = delay_request_submission(Tpc, Tsi, R_jik)
        trsi = delay_recommendation_processing(Tpc, Tsi, Pr_ik) if w_accept == 1 else 0.0
        tsdcloud = delay_remote_cloud(Tsi, R_cloud) if w_accept == 0 else 0.0
        tdi = delay_segments(Sb, Sc, Sr, Tsi, R_ib, R_j1j, R_kj)
        tmj = delay_local_merge(Tpc, Tsi, Prj)
        t_total = total_delay({
            "trp": trp,
            "trsi": trsi,
            "tsdcloud": tsdcloud,
            "tdi": tdi,
            "tmj": tmj,
            "w": w_accept
        })
        sum_delay += t_total

        # ---- energy computations ----
        erp = energy_request(pj_w, Tpc, Tsi, R_jik)
        ed = energy_download(pj_w, Sb, Sc, Sr, Tsi, R_ib, R_j1j, R_kj)
        esd = energy_cloud(pcloud_w, Tsi, R_cloud)
        ecm = energy_comm_total(erp, ed, esd, w_accept)
        ers = energy_server_processing(psi_server, Pr_ik, Tpc, Tsi) if w_accept == 1 else 0.0
        em = energy_local_merge(psi_j, Prj, Tsi, Tpc)
        ekr = energy_kinetic_recovery(zeta, mass, vs, ve)
        eee = energy_environmental_harvest(kappa, tslot)
        sum_eh = sum_T_for_eh * (ekr + eee)
        e_total = energy_total(ecm, ers, em, sum_eh)
        sum_energy += e_total

    # Apply scaling to energy term to normalize it relative to delay
    energy_scale = system_state.get("energy_scale", 1e-5)
    cost = phi * sum_delay + (1.0 - phi) * sum_energy * energy_scale
    return sum_delay, sum_energy, cost

