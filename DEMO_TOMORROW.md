# Demo for Tomorrow

## Quick Start

```
python demo_integrated.py
```

Shows 20 episodes of the 3 algorithms working together on a plot.

## What the Plot Shows

1. **Cost** - total cost over time, should decrease
2. **Delay vs Energy** - the two objectives (red=delay, green=energy)
3. **Battery** - each vehicle's battery level
4. **Power-Splitting** - DDPG policy for harvesting vs transmission

## The Algorithms

**DDPG** - continuous control for power-splitting ratios

- Input: battery levels
- Output: how much power to harvest vs transmit

**(1+1)-ES** - optimizes bandwidth allocation

- Input: power-splitting from DDPG
- Output: best Wb (broadcast) and Wr (return) bandwidth

**TLPURR** - recommender system

- Input: user profiles
- Output: which tasks to accept

## Cost Function

From paper eq(35):

```
Cost = 0.6 * total_delay + 0.4 * total_energy
```

All three algorithms minimize the same thing.

## If They Ask Questions

Q: Why three algorithms?
A: Paper decomposes problem into P1.1 (power), P1.2 (bandwidth), P2 (tasks)

Q: Why does cost change?
A: DDPG learns a better policy each episode. Battery changes affect rates.

Q: What's power-splitting?
A: Eq(18) - splits power between harvesting and transmission. High harvesting = low rate but more battery charge.

Q: Is the THz real?
A: Real physics - path loss, channel fading, realistic SNR

## Files

- `demo_integrated.py` - run this
- `env.py` - environment, returns reward = -cost
- `ddpg_dps.py` - DDPG agent
- `tdb_a_es.py` - (1+1)-ES
- `tlpurr.py` - recommender
- `utils.py` - all the equations
- `config.py` - constants
- `run_experiment.py` - training loop

## Customizing

Edit in `demo_integrated.py`:

- `num_episodes=20` to run longer
- `phi=0.6` to change delay/energy weighting
- `num_buses=3` for different # vehicles
- `num_tasks=2` for different # tasks
