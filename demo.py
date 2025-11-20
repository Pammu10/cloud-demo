# demo.py — run a short demo combining the modules and full cost-based TDBA
import numpy as np
import matplotlib.pyplot as plt

# ✅ absolute imports (so it works when run directly or as module)
from .env import MiniEnv
from .ddpg_dps import DDPGAgent
from .tdb_a_es import OnePlusOneES
from .tlpurr import TLPURR
from .utils import cost_total, channel_gain_thz, rate_shannon, SIGMA2, P_RSU_W, P_VEH_W

# ===================================================================
# ----------- DDPG DEMO ---------------------------------------------
def demo_ddpg():
    """Train the DDPG DPS agent for a few episodes and plot total reward"""
    env = MiniEnv(num_buses=3)
    state_dim = 3
    action_dim = 3
    agent = DDPGAgent(state_dim, action_dim)
    rewards = []

    for ep in range(50):
        total_r = 0
        s = env.state()
        for t in range(100):
            a = agent.act(s)
            s2, r, done, _ = env.step(a)
            agent.store(s, a, r, s2, 0)
            agent.train()
            total_r += r
            s = s2
        rewards.append(total_r)

    plt.figure()
    plt.plot(rewards)
    plt.title("DDPG Total Reward over Episodes")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True)
    plt.show()

# ===================================================================
# ----------- Full TDBA using cost_total() ---------------------------

def example_fitness_from_solution(sol_vector, task_count, system_state, phi=0.5):
    """
    Uses utils.cost_total() to compute paper's cost (delay-energy joint objective).
    sol_vector layout: [Sb, Sc, Sr, Wb, Wr] per task.
    """
    tasks = []
    for t in range(task_count):
        base = t * 5
        Sb, Sc, Sr = sol_vector[base:base+3]
        Wb = sol_vector[base+3]
        Wr = sol_vector[base+4]

        # Normalize fractions Sb+Sc+Sr=1
        s = np.abs(np.array([Sb, Sc, Sr]))
        if s.sum() == 0:
            s = np.array([1/3, 1/3, 1/3])
        s = s / s.sum()
        Sb, Sc, Sr = s

        # Compute simple THz link channel gains and rates for this demo
        freq = system_state.get("thz_freq", 0.1e12)
        kas = system_state.get("kas", 0.0)
        d_ib, d_j1j, d_kj = 20.0, 10.0, 50.0  # demo distances (m)

        g_ib = channel_gain_thz(freq, d_ib, kas)
        g_j1j = channel_gain_thz(freq, d_j1j, kas)
        g_kj = channel_gain_thz(freq, d_kj, kas)

        gamma_ib = (P_VEH_W * g_ib) / (SIGMA2 + 1e-12)
        gamma_j1j = (P_VEH_W * g_j1j) / (SIGMA2 + 1e-12)
        gamma_kj = (P_RSU_W * g_kj) / (SIGMA2 + 1e-12)

        R_ib = rate_shannon(Wb, gamma_ib)
        R_j1j = rate_shannon(Wb, gamma_j1j)
        R_kj = rate_shannon(Wr, gamma_kj)
        R_jik = R_ib
        R_cloud = system_state.get("R_cloud", 1e6)

        task = {
            "Tpc": system_state.get("Tpc", 0.01),
            "Tsi": system_state.get("Tsi", 2e8),  # 200 Mb
            "Sb": Sb, "Sc": Sc, "Sr": Sr,
            "w": system_state.get("w_accept", 0),
            "R_jik": R_jik,
            "R_ib": R_ib,
            "R_j1j": R_j1j,
            "R_kj": R_kj,
            "R_cloud": R_cloud,
            "Pr_ik": system_state.get("Pr_ik", 1e9),
            "Prj": system_state.get("Prj", 1e9),
            "pj_w": P_VEH_W,
            "mass": system_state.get("mass", 1500.0),
            "vs": system_state.get("vs", 15.0),
            "ve": system_state.get("ve", 10.0),
            "server_id": "server", "car_id": "car"
        }
        tasks.append(task)

    _, _, cost = cost_total(phi, tasks, system_state)
    return cost

def demo_tdb_a():
    """Run the (1+1)-ES TDBA optimizer with real cost function"""
    es = OnePlusOneES(task_count=2,
                      bounds={'Wb_min': 10e6, 'Wb_max': 50e6,
                              'Wr_min': 10e6, 'Wr_max': 100e6},
                      mut_strength=0.02)

    system_state = {
        "thz_freq": 0.1e12, "kas": 0.0, "Tpc": 0.01, "Tsi": 200e6,
        "Pr_ik": 2e9, "Prj": 1e9, "pcloud_w": P_RSU_W,
        "psi_map": {"server": 1e-9, "car": 1e-9},
        "kappa_map": {"server": 0.0}, "zeta": 0.0,
        "tslot": 1.0, "sum_T_for_eh": 1
    }

    sol, fit = es.run(
        lambda s: example_fitness_from_solution(s, task_count=2,
                                                system_state=system_state,
                                                phi=0.6),
        iterations=500
    )
    print("TDBA optimized cost (delay+energy):", fit)
    print("Best solution vector:", sol)
    return sol

# ===================================================================
# ----------- TLPURR DEMO -------------------------------------------

def demo_tlpurr():
    """Run TLPURR recommender (Algorithm 3)"""
    contents = [
        {'st': 0.9, 'sl': 0.1, 'sty': 0.6, 'sto': 0.3, 'si': 0.8},
        {'st': 0.2, 'sl': 0.9, 'sty': 0.1, 'sto': 0.7, 'si': 0.5},
        {'st': 0.5, 'sl': 0.5, 'sty': 0.4, 'sto': 0.6, 'si': 0.6}
    ]
    rec = TLPURR(contents)
    user_profile = {'time': 0.8, 'loc': 0.2}
    out = rec.recommend(user_profile, topk=2)
    print("TLPURR top picks:", out)
    return out

# ===================================================================
if __name__ == "__main__":
    demo_ddpg()
    demo_tdb_a()
    demo_tlpurr()
