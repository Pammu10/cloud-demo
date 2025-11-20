# run_experiment.py
"""
End-to-end experiment: DDPG (DPS) <-> TDBA ((1+1)-ES) <-> TLPURR loop,
with plotting of metrics and optional hyperparameter sweeps.

Run examples:
    python -m iov_sim.run_experiment                # normal single run
    python -m iov_sim.run_experiment --fig 3        # Fig.3 learning-rate sweep
    python -m iov_sim.run_experiment --fig 4        # Fig.4 discount factors
    python -m iov_sim.run_experiment --fig 5        # Fig.5 action noise
    python -m iov_sim.run_experiment --fig 6        # Fig.6 throughput/energy
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import time
import argparse
# NOTE: the `server` module uses eventlet/Flask which may monkey-patch
# networking at import-time. Import it lazily and fall back to a no-op
# emitter so experiments can run headless in environments without a
# running visualization server.
def _noop_emit(packet):
    return None

emit_simulation_packet = _noop_emit
try:
    # attempt to import the real emitter if available
    from .server import emit_simulation_packet as _emit
    emit_simulation_packet = _emit
except Exception:
    # keep the no-op emitter if the import fails
    pass
from env import MiniEnv
from ddpg_dps import DDPGAgent
from tdb_a_es import OnePlusOneES
from tlpurr import TLPURR
from utils import (
    cost_total,
    channel_gain_thz,
    rate_with_power_splitting,
    rate_shannon,
    SIGMA2,
    P_VEH_W,
    P_RSU_W,
)
import config as cfg
from config import SYSTEM_STATE_DEFAULT, FITNESS_PHI, ES_ITERS, MUT_INIT, WB, WR


# -------------------------
# Helper: build task_list given ES solution and current rho
# -------------------------
def build_tasks_from_solution(sol_vector, task_count, system_state, rho_vector):
    tasks = []
    rho0 = float(rho_vector[0]) if len(rho_vector) > 0 else 0.0
    for t in range(task_count):
        base = t * 5
        Sb, Sc, Sr = sol_vector[base:base + 3]
        Wb = float(np.clip(sol_vector[base + 3], 1e5, WB))
        Wr = float(np.clip(sol_vector[base + 4], 1e5, WR))

        s = np.abs(np.array([Sb, Sc, Sr], dtype=float))
        if s.sum() == 0:
            s = np.array([1 / 3, 1 / 3, 1 / 3])
        s = s / s.sum()
        Sb, Sc, Sr = map(float, s)

        freq = system_state.get("thz_freq", SYSTEM_STATE_DEFAULT["thz_freq"])
        kas = system_state.get("kas", SYSTEM_STATE_DEFAULT["kas"])
        d_ib = system_state.get("d_ib", 20.0)
        d_j1j = system_state.get("d_j1j", 10.0)
        d_kj = system_state.get("d_kj", 50.0)

        g_ib = channel_gain_thz(freq, d_ib, kas)
        g_j1j = channel_gain_thz(freq, d_j1j, kas)
        g_kj = channel_gain_thz(freq, d_kj, kas)

        gamma_ib = (P_VEH_W * g_ib) / (SIGMA2 + 1e-12)
        gamma_j1j = (P_VEH_W * g_j1j) / (SIGMA2 + 1e-12)
        gamma_kj = (P_RSU_W * g_kj) / (SIGMA2 + 1e-12)

        R_ib = rate_with_power_splitting(Wb, gamma_ib, rho0)
        R_j1j = rate_with_power_splitting(Wb, gamma_j1j, rho0)
        R_kj = rate_shannon(Wr, gamma_kj)

        R_jik = R_ib
        R_cloud = system_state.get("R_cloud", SYSTEM_STATE_DEFAULT.get("R_CLOUD_DEFAULT", 1e6))

        task = {
            "Tpc": system_state.get("Tpc", SYSTEM_STATE_DEFAULT["Tpc"]),
            "Tsi": system_state.get("Tsi", SYSTEM_STATE_DEFAULT["Tsi"]),
            "Sb": Sb, "Sc": Sc, "Sr": Sr,
            "w": system_state.get("w_accept", 0),
            "R_jik": R_jik,
            "R_ib": R_ib,
            "R_j1j": R_j1j,
            "R_kj": R_kj,
            "R_cloud": R_cloud,
            "Pr_ik": system_state.get("Pr_ik", SYSTEM_STATE_DEFAULT["Pr_ik"]),
            "Prj": system_state.get("Prj", SYSTEM_STATE_DEFAULT["Prj"]),
            "pj_w": P_VEH_W,
            "mass": system_state.get("mass", SYSTEM_STATE_DEFAULT.get("MASS_VEH", 1500.0)),
            "vs": system_state.get("vs", SYSTEM_STATE_DEFAULT.get("V_START", 15.0)),
            "ve": system_state.get("ve", SYSTEM_STATE_DEFAULT.get("V_END", 10.0)),
            "server_id": "server", "car_id": "car"
        }
        tasks.append(task)
    return tasks


# -------------------------
# Core experiment
# -------------------------
def run_experiment(
    episodes=100,
    es_iters_per_episode=100,
    task_count=2,
    use_tlpurr=True,
    seed=42,
    alpha_a=None,
    alpha_c=None,
    gamma=None,
    action_noise=0.05,
    plot_mode=None,
):
    np.random.seed(seed)

    # allow hyperparameter overrides
    if alpha_a is not None: cfg.ALPHA_A = alpha_a
    if alpha_c is not None: cfg.ALPHA_C = alpha_c
    if gamma is not None:   cfg.GAMMA = gamma

    env = MiniEnv(num_buses=3)
    state_dim, action_dim = env.num_buses, env.num_buses
    agent = DDPGAgent(state_dim, action_dim)
    es = OnePlusOneES(task_count=task_count,
                      bounds={'Wb_min': 10e6, 'Wb_max': 50e6, 'Wr_min': 10e6, 'Wr_max': 100e6},
                      mut_strength=MUT_INIT)
    contents = [{'st': np.random.rand(), 'sl': np.random.rand(), 'sty': np.random.rand(),
                 'sto': np.random.rand(), 'si': np.random.rand()} for _ in range(10)]
    tlp = TLPURR(contents)

    history = {"episode": [], "cost": [], "delay": [], "energy": [],
               "reward": [], "throughput": [], "energy_cost": []}
    start_time = time.time()

    for ep in range(episodes):
        s = env.state()
        rho = agent.act(s, noise=action_noise)

        ws = []
        for t in range(task_count):
            user_profile = {'time': float(np.random.rand()), 'loc': float(np.random.rand())}
            recs = tlp.recommend(user_profile, topk=3)
            best_si = recs[0]['si'] if len(recs) > 0 else 0.0
            ws.append(1 if best_si > 0.6 else 0)

        system_state = dict(SYSTEM_STATE_DEFAULT)
        system_state.update({"w_accept": None})
        def fitness_for_es(sol_vector):
            tasks = build_tasks_from_solution(sol_vector, task_count, system_state, rho)
            for i, t in enumerate(tasks):
                t['w'] = ws[i] if i < len(ws) else 0
            _, _, cost = cost_total(FITNESS_PHI, tasks, system_state)
            return float(cost)
        sol, fit = es.run(fitness_for_es, iterations=es_iters_per_episode)

        best_tasks = build_tasks_from_solution(sol, task_count, system_state, rho)
        for i, t in enumerate(best_tasks):
            t['w'] = ws[i] if i < len(ws) else 0
        total_delay, total_energy, total_cost = cost_total(FITNESS_PHI, best_tasks, system_state)
        reward = -float(total_cost)
        s2, env_reward, _, info = env.step(rho)
        shaped_reward = 0.5 * (-total_cost) + 0.5 * env_reward

        agent.store(s, rho, shaped_reward, s2, 0.0)
        agent.train()

        # Visualization emit (unchanged)
        try:
            buses_list = []
            for i in range(env.num_buses):
                buses_list.append({
                    "id": f"bus{i}",
                    "x": float(20 + i * 30 + np.random.randn() * 3),
                    "y": float(50 + np.random.randn() * 5),
                    "battery": float(env.batt[i]),
                    "rho": float(np.clip(rho[i], 0.0, 1.0))
                })
            cars_list = []
            for i, t in enumerate(best_tasks):
                cars_list.append({
                    "id": f"car{i}",
                    "x": float(10 + i * 40 + np.random.randn() * 5),
                    "y": float(70 + np.random.randn() * 4),
                    "connectedBus": "bus0" if len(buses_list) else None
                })
            rsus_list = [{"id": "rsu1", "x": 50.0, "y": 50.0}]
            packet = {"buses": buses_list, "cars": cars_list, "rsus": rsus_list}
            emit_simulation_packet(packet)
            time.sleep(0.25)
        except Exception as e:
            print(f"[WARN] Visualization emit failed: {e}")

        # logging
        history["episode"].append(ep)
        history["cost"].append(total_cost)
        history["delay"].append(total_delay)
        history["energy"].append(total_energy)
        history["reward"].append(shaped_reward)
        history["throughput"].append(info.get("throughput", 0.0))
        history["energy_cost"].append(info.get("energy_cost", 0.0))

        if (ep + 1) % max(1, episodes // 10) == 0:
            print(f"Ep {ep+1}/{episodes} | cost={total_cost:.3e} delay={total_delay:.3e} "
                  f"energy={total_energy:.3e} reward={shaped_reward:.3e}")

    print(f"Experiment finished in {time.time() - start_time:.1f}s")

    # -------------------------
    # Plot results by mode (only if a plot_mode is specified)
    # If plot_mode is None we return the history for external/combined plotting.
    # -------------------------
    if plot_mode is None:
        return history

    if plot_mode == "throughput":
        fig, ax1 = plt.subplots(figsize=(6, 4))
        ax2 = ax1.twinx()
        ax1.plot(history["episode"], history["throughput"], label="Throughput", color="tab:blue")
        ax1.plot(history["episode"], history["energy_cost"], label="Energy cost", color="tab:orange")
        ax2.plot(history["episode"], history["reward"], "g--", label="Weighted reward")
        ax1.set_ylabel("Throughput / Energy cost")
        ax2.set_ylabel("Weighted score")
        ax1.legend(loc="upper left"); ax2.legend(loc="upper right")
        plt.title("Throughput & charging energy over time")
        plt.grid(True); plt.tight_layout(); plt.show()
    else:
        label = ""
        if plot_mode == "lr": label = f"alpha_a={cfg.ALPHA_A}, alpha_c={cfg.ALPHA_C}"
        if plot_mode == "gamma": label = f"gamma={cfg.GAMMA}"
        if plot_mode == "noise": label = f"noise={action_noise}"
        plt.plot(history["episode"], history["reward"], label=label)
        plt.xlabel("Iteration round"); plt.ylabel("Cumulative reward")
        if plot_mode == "lr": plt.title("Effect of learning rates on DPS")
        if plot_mode == "gamma": plt.title("Effect of discount factor on DPS")
        if plot_mode == "noise": plt.title("Effect of action noise on DPS")
        plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

    return history


# -------------------------
# Entry point and sweep driver
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fig", type=int, help="Generate paper figure (3-6)")
    args = parser.parse_args()

    if not args.fig:
        run_experiment(episodes=60, es_iters_per_episode=80,
                       task_count=2, use_tlpurr=True, seed=7)
    elif args.fig == 3:
        # Run each LR pair but collect histories and plot them on the same figure
        lr_pairs = [(0.001,0.002),(0.002,0.004),(0.0002,0.0004),(0.0004,0.0008)]
        histories = []
        labels = []
        for idx, (aa, ac) in enumerate(lr_pairs):
            seed_val = 42 + idx
            h = run_experiment(episodes=500, es_iters_per_episode=50,
                               alpha_a=aa, alpha_c=ac, plot_mode=None, seed=seed_val)
            histories.append(h)
            labels.append(f'alpha_a={aa}, alpha_c={ac}')
        # single combined plot
        plt.figure(figsize=(10,6))
        for h, lbl in zip(histories, labels):
            plt.plot(h['episode'], h['cost'], label=lbl, linewidth=2)
        plt.xlabel('Episode'); plt.ylabel('Cost'); plt.title('Fig 3: Learning rate sweep (combined)')
        plt.legend(); plt.grid(True); plt.tight_layout()
        outdir = os.path.join(os.path.dirname(__file__), 'demo_figs')
        os.makedirs(outdir, exist_ok=True)
        plt.savefig(os.path.join(outdir, 'fig3_combined.png'), dpi=150, bbox_inches='tight')
        plt.show()
    elif args.fig == 4:
        gammas = [0.9,0.95,0.99]
        histories = []
        for idx, g in enumerate(gammas):
            seed_val = 100 + idx
            h = run_experiment(episodes=500, es_iters_per_episode=50,
                               gamma=g, plot_mode=None, seed=seed_val)
            histories.append((g,h))
        plt.figure(figsize=(10,6))
        for g,h in histories:
            plt.plot(h['episode'], h['cost'], label=f'gamma={g}', linewidth=2)
        plt.xlabel('Episode'); plt.ylabel('Cost'); plt.title('Fig 4: Discount factor sweep (combined)')
        plt.legend(); plt.grid(True); plt.tight_layout()
        outdir = os.path.join(os.path.dirname(__file__), 'demo_figs')
        os.makedirs(outdir, exist_ok=True)
        plt.savefig(os.path.join(outdir, 'fig4_combined.png'), dpi=150, bbox_inches='tight')
        plt.show()
    elif args.fig == 5:
        noises = [0.1,0.08,0.05,0.02]
        histories = []
        for idx, eps in enumerate(noises):
            seed_val = 200 + idx
            h = run_experiment(episodes=500, es_iters_per_episode=50,
                               action_noise=eps, plot_mode=None, seed=seed_val)
            histories.append((eps,h))
        plt.figure(figsize=(10,6))
        for eps,h in histories:
            plt.plot(h['episode'], h['cost'], label=f'noise={eps}', linewidth=2)
        plt.xlabel('Episode'); plt.ylabel('Cost'); plt.title('Fig 5: Action noise sweep (combined)')
        plt.legend(); plt.grid(True); plt.tight_layout()
        outdir = os.path.join(os.path.dirname(__file__), 'demo_figs')
        os.makedirs(outdir, exist_ok=True)
        plt.savefig(os.path.join(outdir, 'fig5_combined.png'), dpi=150, bbox_inches='tight')
        plt.show()
    elif args.fig == 6:
        run_experiment(episodes=500, es_iters_per_episode=50,
                       plot_mode="throughput")
