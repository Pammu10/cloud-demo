#!/usr/bin/env python3
"""
🎯 INTEGRATED 3-ALGORITHM DEMO
===============================

Demonstrates the paper's complete framework with all 3 algorithms working together:

1. DDPG (Deep Deterministic Policy Gradient) - Dynamic Power Splitting (DPS)
   → Learns optimal ρ_i (power-splitting ratio) to minimize joint cost

2. (1+1)-ES (1+1 Evolution Strategy) - Task Delay/Bandwidth Allocation (TDBA)
   → Evolves bandwidth allocation (Wb, Wr) to minimize cost

3. TLPURR (Temporal-Locality-aware Popularity-based User Recommendation)
   → Recommends content based on user profile for task acceptance decision

All 3 algorithms optimize the SAME objective: Minimize Cost = φ*T_total + (1-φ)*E_total
(Paper equation 35)

Run: python -m iov_sim.demo_integrated
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
import sys

from env import MiniEnv
from ddpg_dps import DDPGAgent
from tdb_a_es import OnePlusOneES
from tlpurr import TLPURR
from utils import (cost_total, channel_gain_thz, rate_shannon, rate_with_power_splitting, SIGMA2, P_RSU_W, P_VEH_W)


class IntegratedDemo:
    """
    Complete demo showing 3 algorithms optimizing joint cost function (eq 35).
    
    Metrics visualized:
    - Cost optimization trajectory
    - Delay vs Energy trade-off
    - Battery management (environment state)
    - Power-splitting decisions (DDPG actions)
    - Bandwidth allocation (ES solutions)
    - Content recommendations (TLPURR decisions)
    """
    
    def __init__(self, num_episodes=50, num_buses=30, num_vehicles=30, phi=0.6):
        """
        Args:
            num_episodes: Number of training episodes
            num_buses: Number of Buses (M) - Infrastructure/Relays
            num_vehicles: Number of Normal Vehicles (N) - Active Agents
            phi: Cost weight factor
        """
        self.num_episodes = num_episodes
        self.num_buses = num_buses
        self.num_vehicles = num_vehicles
        self.phi = phi
        
        print("\n" + "="*75)
        print("🚀 INITIALIZING 3-ALGORITHM INTEGRATED DEMO")
        print("="*75)
        
        # Algorithm 1: DDPG for power-splitting optimization
        print(f"  [1/3] DDPG Agent (DPS) for {num_vehicles} Vehicles...", end=" ", flush=True)
        self.env = MiniEnv(num_vehicles=num_vehicles)
        self.ddpg = DDPGAgent(num_vehicles, num_vehicles)
        print("✓")
        
        # Algorithm 2: (1+1)-ES for bandwidth optimization
        print("  [2/3] (1+1)-ES Optimizer (TDBA)...", end=" ", flush=True)
        self.es = OnePlusOneES(
            task_count=num_vehicles, # One task per vehicle
            bounds={'Wb_min': 10e6, 'Wb_max': 50e6, 'Wr_min': 10e6, 'Wr_max': 100e6},
            mut_strength=0.1
        )
        print("✓")
        
        # Algorithm 3: TLPURR for recommendations
        print("  [3/3] TLPURR Recommender...", end=" ", flush=True)
        self.contents = [
            {'st': 0.9, 'sl': 0.1, 'sty': 0.6, 'sto': 0.3, 'si': 0.8, 'id': 'video'},
            {'st': 0.2, 'sl': 0.9, 'sty': 0.1, 'sto': 0.7, 'si': 0.5, 'id': 'document'},
            {'st': 0.5, 'sl': 0.5, 'sty': 0.4, 'sto': 0.6, 'si': 0.6, 'id': 'audio'},
        ]
        self.tlpurr = TLPURR(self.contents)
        print("✓")
        
        print("="*75 + "\n")
        
        # Metrics storage
        self.metrics = {
            'episode': [],
            'cost': [],
            'delay': [],
            'energy': [],
            'reward': [],
            'battery': [],
            'rho': [],
            'recommended': [],
            'es_fitness': [],
            'acceptance_rate': []
        }
        
        # System state for cost computation (matches run_experiment.py)
        self.system_state = {
            "thz_freq": 0.1e12,
            "kas": 0.0,
            "Tpc": 0.01,
            "Tsi": 200e6,
            "Pr_ik": 2e9,
            "Prj": 1e9,
            "pcloud_w": P_RSU_W,
            "psi_map": {"server": 1e-9, "car": 1e-9},
            "kappa_map": {"server": 0.0},
            "zeta": 0.4,
            "tslot": 1.0,
            "sum_T_for_eh": 1,
            "w_accept": 1,
            "R_cloud": 1e6,
            "mass": 1500.0,
            "vs": 15.0,
            "ve": 10.0
        }

    def build_tasks_from_es_solution(self, sol_vector, rho_vector):
        """
        Convert ES solution vector to task list for cost computation.
        
        ES solution: [Sb0, Sc0, Sr0, Wb0, Wr0, Sb1, Sc1, Sr1, Wb1, Wr1, ...]
        
        Returns list of task dicts with all fields needed for cost_total()
        """
        tasks = []
        rho0 = float(rho_vector[0]) if len(rho_vector) > 0 else 0.5
        
        for t in range(self.num_vehicles):
            base = t * 5
            Sb, Sc, Sr = sol_vector[base:base+3]
            Wb = float(np.clip(sol_vector[base+3], 1e6, 50e6))
            Wr = float(np.clip(sol_vector[base+4], 1e6, 100e6))
            
            # Normalize split fractions (Sb+Sc+Sr=1)
            s = np.abs(np.array([Sb, Sc, Sr]))
            if s.sum() == 0:
                s = np.array([1/3, 1/3, 1/3])
            s = s / s.sum()
            Sb, Sc, Sr = map(float, s)
            
            # Compute THz channel gains at fixed distances
            freq = 0.1e12
            d_ib, d_j1j, d_kj = 20.0, 10.0, 50.0
            
            g_ib = channel_gain_thz(freq, d_ib, 0.0)
            g_j1j = channel_gain_thz(freq, d_j1j, 0.0)
            g_kj = channel_gain_thz(freq, d_kj, 0.0)
            
            # Compute SNRs
            gamma_ib = (P_VEH_W * g_ib) / (SIGMA2 + 1e-12)
            gamma_j1j = (P_VEH_W * g_j1j) / (SIGMA2 + 1e-12)
            gamma_kj = (P_RSU_W * g_kj) / (SIGMA2 + 1e-12)
            
            # Achievable rates with power-splitting (eq 18)
            R_ib = rate_with_power_splitting(Wb, gamma_ib, rho0)
            R_j1j = rate_with_power_splitting(Wb, gamma_j1j, rho0)
            R_kj = rate_shannon(Wr, gamma_kj)
            R_jik = R_ib
            
            # Build task dict (matches format in run_experiment.py)
            task = {
                "Tpc": 0.01,
                "Tsi": 200e6,
                "Sb": Sb, "Sc": Sc, "Sr": Sr,
                "w": 1,
                "R_jik": R_jik, "R_ib": R_ib, "R_j1j": R_j1j, "R_kj": R_kj,
                "R_cloud": 1e6,
                "Pr_ik": 2e9, "Prj": 1e9,
                "pj_w": P_VEH_W,
                "mass": 1500.0, "vs": 15.0, "ve": 10.0,
                "server_id": "server", "car_id": f"car_{t}"
            }
            tasks.append(task)
        
        return tasks

    def fitness_for_es(self, sol_vector):
        """Fitness function for ES: minimize joint cost (eq 35)"""
        # Use current DDPG action (power-splitting) for rate computation
        rho = self.metrics['rho'][-1] if self.metrics['rho'] else np.ones(self.num_vehicles) * 0.5
        tasks = self.build_tasks_from_es_solution(sol_vector, rho)
        _, _, cost = cost_total(self.phi, tasks, self.system_state)
        return float(cost)
    
    def run_episode(self, episode_num):
        """
        Run one complete episode with all 3 algorithms coordinating.
        
        Flow:
        1. DDPG decides power-splitting ratios ρ
        2. (1+1)-ES optimizes bandwidth allocation
        3. TLPURR recommends content for task acceptance
        4. Compute joint cost (eq 35)
        5. Train DDPG
        6. Update battery state
        """
        # Step 1: DDPG selects power-splitting action
        s = self.env.state()
        # Gradually reduce noise as training progresses for better convergence
        noise = max(0.01, 0.1 - (episode_num / self.num_episodes) * 0.08)
        rho = self.ddpg.act(s, noise=noise)
        self.metrics['rho'].append(rho.copy())
        
        # Step 2: (1+1)-ES optimizes bandwidth
        # More iterations for better solutions
        es_iters = 50 + int(20 * (episode_num / self.num_episodes))
        sol, fit = self.es.run(self.fitness_for_es, iterations=es_iters)
        self.metrics['es_fitness'].append(fit)
        
        # Build tasks from ES solution
        tasks = self.build_tasks_from_es_solution(sol, rho)
        
        # Step 3: TLPURR makes recommendation
        user_profile = {
            'time': np.random.rand(),
            'loc': np.random.rand()
        }
        recommendations = self.tlpurr.recommend(user_profile, topk=3)
        top_rec = recommendations[0]['id'] if recommendations else 'none'
        self.metrics['recommended'].append(top_rec)
        
        # Task acceptance based on recommendation quality
        best_si = recommendations[0]['si'] if recommendations else 0.0
        w_accept = 1 if best_si > 0.5 else 0
        self.metrics['acceptance_rate'].append(w_accept)
        
        for task in tasks:
            task['w'] = w_accept
        
        # Step 4: Compute joint cost per paper (eq 35)
        total_delay, total_energy, total_cost = cost_total(
            self.phi, tasks, self.system_state
        )
        reward = -float(total_cost)
        
        # Step 5: Environment step and DDPG training
        s2, env_reward, _, _ = self.env.step(rho)
        shaped_reward = 0.5 * reward + 0.5 * env_reward
        
        self.ddpg.store(s, rho, shaped_reward, s2, 0.0)
        self.ddpg.train()
        
        # Log metrics
        self.metrics['episode'].append(episode_num)
        self.metrics['cost'].append(total_cost)
        self.metrics['delay'].append(total_delay)
        self.metrics['energy'].append(total_energy)
        self.metrics['reward'].append(shaped_reward)
        self.metrics['battery'].append(self.env.batt.copy())
        
        return {
            'episode': episode_num,
            'cost': total_cost,
            'delay': total_delay,
            'energy': total_energy,
            'reward': shaped_reward,
            'rho': rho.copy(),
            'recommended': top_rec,
            'w_accept': w_accept,
            'battery': self.env.batt.copy(),
            'es_fitness': fit
        }
    
    def run_demo(self):
        """Run full demo across all episodes"""
        print("\n" + "="*75)
        print("🎬 RUNNING INTEGRATED DEMO")
        print("="*75)
        print(f"Episodes: {self.num_episodes}")
        print(f"Episodes: {self.num_episodes}")
        print(f"Buses (M): {self.num_buses}")
        print(f"Vehicles (N): {self.num_vehicles}")
        print(f"Cost Weight (φ): {self.phi} (delay weight)")
        print("="*75 + "\n")
        
        start_time = time.time()
        
        for ep in range(self.num_episodes):
            result = self.run_episode(ep)
            
            # Print progress every 10% or on first episode
            if (ep + 1) % max(1, self.num_episodes // 10) == 0 or ep == 0:
                battery_mean = result['battery'].mean()
                rho_mean = result['rho'].mean()
                
                print(f"  Ep {ep+1:3d}/{self.num_episodes} │ "
                      f"Cost={result['cost']:8.3e} │ "
                      f"Delay={result['delay']:8.3e}s │ "
                      f"Energy={result['energy']:8.3e}J │ "
                      f"Batt={battery_mean:5.2f} │ "
                      f"ρ_avg={rho_mean:5.2f} │ "
                      f"Rec={result['recommended']:9s}")
        
        elapsed = time.time() - start_time
        
        # Print summary
        print("\n" + "="*75)
        print("📊 DEMO SUMMARY")
        print("="*75)
        initial_cost = self.metrics['cost'][0]
        final_cost = self.metrics['cost'][-1]
        cost_reduction = (initial_cost - final_cost) / initial_cost * 100
        
        print(f"  Initial Cost:  {initial_cost:.3e}")
        print(f"  Final Cost:    {final_cost:.3e}")
        print(f"  Reduction:     {cost_reduction:+.1f}%")
        print(f"  Time:          {elapsed:.1f}s")
        print("="*75 + "\n")
    
    def plot_results(self):
        """Create comprehensive 4-panel visualization"""
        fig = plt.figure(figsize=(16, 10))
        gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)
        
        episodes = self.metrics['episode']
        
        # ---- Panel 1: Cost Optimization (Main Objective) ----
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(episodes, self.metrics['cost'], 'b-o', linewidth=2.5, markersize=5, label='Cost')
        ax1.fill_between(episodes, 
                         np.array(self.metrics['cost']) * 0.9,
                         np.array(self.metrics['cost']) * 1.1,
                         alpha=0.15, color='blue')
        ax1.set_xlabel("Episode", fontsize=11, fontweight='bold')
        ax1.set_ylabel("Cost = φ·T + (1-φ)·E (eq 35)", fontsize=11, fontweight='bold')
        ax1.set_title("📊 Algorithm 1+2: DDPG+ES Joint Optimization", fontsize=12, fontweight='bold')
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # ---- Panel 2: Delay vs Energy Trade-off ----
        ax2 = fig.add_subplot(gs[0, 1])
        ax2_twin = ax2.twinx()
        
        line1 = ax2.plot(episodes, self.metrics['delay'], 'r-s', linewidth=2.5, 
                        markersize=5, label='Delay')
        line2 = ax2_twin.plot(episodes, self.metrics['energy'], 'g-^', linewidth=2.5, 
                             markersize=5, label='Energy')
        
        ax2.set_xlabel("Episode", fontsize=11, fontweight='bold')
        ax2.set_ylabel("Delay (s)", fontsize=11, fontweight='bold', color='r')
        ax2_twin.set_ylabel("Energy (J)", fontsize=11, fontweight='bold', color='g')
        ax2.set_title("⚖️  Delay vs Energy Trade-off (φ=0.6)", fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.tick_params(axis='y', labelcolor='r')
        ax2_twin.tick_params(axis='y', labelcolor='g')
        
        # ---- Panel 3: Battery States (Environment Dynamics) ----
        ax3 = fig.add_subplot(gs[1, 0])
        battery_array = np.array(self.metrics['battery'])
        # Use a colormap to handle any number of vehicles
        cmap = plt.get_cmap('viridis')
        colors = [cmap(i) for i in np.linspace(0, 1, self.num_buses)]
        
        for i in range(self.num_buses):
            ax3.plot(episodes, battery_array[:, i], 'o-', 
                    label=f'Bus {i}', linewidth=2.5, markersize=5, color=colors[i])
        
        ax3.set_xlabel("Episode", fontsize=11, fontweight='bold')
        ax3.set_ylabel("Battery State of Charge", fontsize=11, fontweight='bold')
        ax3.set_title("🔋 Environment: Bus Battery Levels", fontsize=12, fontweight='bold')
        ax3.set_ylim([0, 1])
        ax3.legend(loc='best', fontsize=10, ncol=self.num_buses)
        ax3.grid(True, alpha=0.3, linestyle='--')
        
        # ---- Panel 4: Power-Splitting Ratios (DPS Actions) ----
        ax4 = fig.add_subplot(gs[1, 1])
        rho_array = np.array(self.metrics['rho'])
        
        for i in range(self.num_buses):
            ax4.plot(episodes, rho_array[:, i], 'o-', 
                    label=f'Bus {i}', linewidth=2.5, markersize=5, color=colors[i])
        
        ax4.set_xlabel("Episode", fontsize=11, fontweight='bold')
        ax4.set_ylabel("Power-Splitting Ratio ρ", fontsize=11, fontweight='bold')
        ax4.set_title("⚡ DPS: Power-Splitting Actions", fontsize=12, fontweight='bold')
        ax4.set_ylim([0, 1])
        ax4.legend(loc='best', fontsize=10, ncol=self.num_buses)
        ax4.grid(True, alpha=0.3, linestyle='--')
        
        # Main title
        plt.suptitle(
            "🎯 Integrated 3-Algorithm Demo: DDPG (DPS) + (1+1)-ES (TDBA) + TLPURR\n"
            "Joint Optimization: Minimize Cost = φ·T_total + (1-φ)·E_total (Paper Eq. 35)",
            fontsize=14, fontweight='bold', y=0.995
        )
        
        return fig


def main():
    """Main entry point"""
    print("\n" + "🎯 "*20)
    print("\n  INTEGRATED 3-ALGORITHM DEMO FOR TOMORROW'S PRESENTATION")
    print("\n" + "🎯 "*20)
    
    # Run demo
    demo = IntegratedDemo(num_episodes=50, num_buses=3, num_vehicles=10, phi=0.6)
    demo.run_demo()
    
    # Plot results
    print("📈 Creating visualization...")
    fig = demo.plot_results()
    plt.tight_layout()
    plt.show()
    
    print("✅ Demo complete!")


if __name__ == "__main__":
    main()
