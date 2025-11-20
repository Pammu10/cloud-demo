# IoV Sim

Implementation of joint optimization of delay and energy consumption in IoV networks.

## What's in here

- `ddpg_dps.py` - DDPG agent for power-splitting control
- `tdb_a_es.py` - (1+1)-ES for bandwidth allocation
- `tlpurr.py` - recommender for task acceptance
- `utils.py` - physics equations and calculations
- `config.py` - constants
- `env.py` - environment
- `demo_integrated.py` - demo showing all 3 algorithms

## Setup

```
pip install -r requirements.txt
```

## Run

```
python demo_integrated.py
```

Shows 20 episodes with 4 plots.

## Files

- Core algorithms: `ddpg_dps.py`, `tdb_a_es.py`, `tlpurr.py`
- Physics: `utils.py`, `config.py`
- Environment: `env.py`
- Training: `run_experiment.py`
- Server: `server.py`

See `DEMO_TOMORROW.md` for more details on the demo.
