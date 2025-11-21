# IoV Simulation Codebase Guide

This document provides a deep dive into the codebase for the **Integrated IoV Simulation Demo**. It explains the purpose of each file, the key algorithms, and how they work together to optimize the system.

## 1. Project Overview

The project simulates an **Internet of Vehicles (IoV)** environment where vehicles offload computational tasks to Edge Servers (RSUs). The goal is to minimize a **Joint Cost** function that balances **Delay** (latency) and **Energy Consumption**.

The system uses three cooperating algorithms:
1.  **DDPG (Deep Deterministic Policy Gradient)**: Optimizes **Power Splitting (DPS)** for energy harvesting.
2.  **(1+1)-ES (Evolution Strategy)**: Optimizes **Bandwidth Allocation (TDBA)** for task offloading.
3.  **TLPURR**: A Recommender System that decides which tasks to accept based on popularity and user profiles.

---

## 2. File-by-File Breakdown

### `config.py` (The Configuration Hub)
*   **Purpose**: Centralizes all simulation parameters and constants.
*   **Key Parameters**:
    *   `BATTERY_CAPACITY_J`: Battery capacity (set to 3.6 MJ = 1 kWh).
    *   `ENERGY_SCALE`: Scaling factor (1e-5) to normalize energy values in the cost function.
    *   `V_START`, `V_END`: Vehicle velocities for kinetic energy recovery.
    *   `ALPHA_A`, `ALPHA_C`: Learning rates for the DDPG Actor and Critic.
*   **Why it matters**: Changing values here affects the entire simulation. This is where you tune the physics and learning hyperparameters.

### `utils.py` (The Mathematical Backbone)
*   **Purpose**: Implements all the physics and cost equations from the research paper.
*   **Key Functions**:
    *   `cost_total(phi, ...)`: The master function. Calculates `Cost = phi * Delay + (1-phi) * Energy`.
    *   `channel_gain_thz(...)`: Computes THz channel gain including path loss and absorption.
    *   `rate_with_power_splitting(...)`: Calculates data rate using Shannon's formula adapted for power splitting (Eq 18).
    *   `energy_...` and `delay_...`: Various helper functions for specific components (transmission, processing, harvesting).
*   **Why it matters**: This file defines the "ground truth" of the simulation. If the math here is wrong, the results are meaningless.

### `env.py` (The RL Environment)
*   **Purpose**: Defines the `MiniEnv` class, which simulates the physical world for the DDPG agent.
*   **Key Logic**:
    *   `step(action)`: Takes power-splitting ratios ($\rho$) as input.
    *   Calculates rewards based on the negative of the `cost_total`.
    *   Updates battery levels based on energy harvesting (Kinetic + Environmental) and consumption.
*   **Why it matters**: This is the bridge between the abstract algorithms and the physical simulation. It enforces the battery constraints and provides feedback (rewards).

### `ddpg_dps.py` (The Power Optimizer)
*   **Purpose**: Implements the DDPG agent for **Dynamic Power Splitting (DPS)**.
*   **Components**:
    *   **Actor**: Neural network that outputs power-splitting ratios ($\rho \in [0, 1]$).
    *   **Critic**: Neural network that estimates the value (Q-value) of actions.
    *   **Replay Buffer**: Stores experiences for training.
*   **Why it matters**: This agent learns to balance energy harvesting vs. data transmission. High $\rho$ means more energy but lower data rate (higher delay).

### `tdb_a_es.py` (The Bandwidth Optimizer)
*   **Purpose**: Implements the **(1+1)-Evolution Strategy** for **Task Delay/Bandwidth Allocation (TDBA)**.
*   **Logic**:
    *   Maintains a "parent" solution (bandwidths $W_b, W_r$ and probabilities $S_b, S_c, S_r$).
    *   Generates a "kid" by adding noise (mutation).
    *   If the kid has a lower cost, it becomes the new parent.
*   **Why it matters**: Bandwidth is a scarce resource. This algorithm finds the optimal split between broadcast and return channels to minimize delay.

### `tlpurr.py` (The Recommender)
*   **Purpose**: Implements **TLPURR** (Temporal-Locality-aware Popularity-based User Recommendation).
*   **Logic**:
    *   Calculates a `ComScore` based on user profile and content attributes.
    *   Recommends the most relevant content.
*   **Why it matters**: Determines the `w_accept` parameter. High-quality recommendations lead to local caching/processing, reducing offloading delay.

### `demo_integrated.py` (The Orchestrator)
*   **Purpose**: The main script that ties everything together.
*   **Flow**:
    1.  Initializes DDPG, ES, and TLPURR.
    2.  Runs a loop of episodes.
    3.  In each episode:
        *   DDPG chooses power splitting.
        *   ES optimizes bandwidth.
        *   TLPURR makes recommendations.
        *   `env.step()` updates the world.
        *   Metrics are logged.
    4.  Plots the results.
*   **Why it matters**: This is the entry point. It demonstrates the joint optimization in action.

---

## 3. Key Concepts

### The Joint Cost Function
The heart of the optimization is Equation 35:
$$ Cost = \phi \times T_{total} + (1-\phi) \times E_{total} $$
*   **$\phi$ (phi)**: Weighting factor. $\phi=0.6$ means we care 60% about Delay and 40% about Energy.
*   **Trade-off**: Reducing delay usually costs more energy (higher transmission power). Saving energy usually increases delay (lower rates). The algorithms find the "sweet spot".

### Power Splitting (DPS)
Vehicles receive a signal that carries both **Information** and **Energy**.
*   **$\rho$ (rho)**: The fraction of power diverted to the battery.
*   **$1-\rho$**: The fraction used for decoding information.
*   **DDPG's Job**: Adjust $\rho$ dynamically based on battery level. Low battery $\rightarrow$ increase $\rho$ (harvest more). High battery $\rightarrow$ decrease $\rho$ (transmit faster).

### Energy Harvesting
Vehicles harvest energy from two sources:
1.  **RF Signals**: From the RSU (controlled by $\rho$).
2.  **Kinetic Energy**: Regenerative braking (controlled by velocity changes `V_START` $\rightarrow$ `V_END`).
This harvested energy recharges the battery, allowing the system to run longer.

---

## 4. Running the Demo

To see all this in action, simply run the notebook `demo.ipynb` or the script:
```bash
python demo_integrated.py
```
This will launch the simulation with 30 buses and 30 tasks, showing the optimization progress in real-time.
