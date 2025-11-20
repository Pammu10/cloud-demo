# IoV Sim — Reproducing "Joint Optimization of Delay and Energy Consumption in Urban IoV"

This repository contains a minimal research prototype that implements the three core components from the paper:

- DDPG-based DPS agent (see `ddpg_dps.py`)
- A simple (1+1)-Evolution Strategy for task-splitting and bandwidth allocation (`tdb_a_es.py`)
- A time-location preference recommender (TLPURR) (`tlpurr.py`)
- Utility functions implementing channel/rate/delay/energy equations (`utils.py`) and scenario constants (`config.py`)

Quick start (Windows, using provided virtualenv):

1. Create & activate a virtual environment (optional but recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run a short experiment (headless):

```powershell
C:\Users\pramo\iov_sim\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, r'C:\Users\pramo'); import iov_sim.run_experiment as re; re.run_experiment(episodes=20, es_iters_per_episode=50, task_count=2, seed=7)"
```

4. Run unit tests:

```powershell
pytest -q
```

Notes & next steps

- Constants and equations are centralized in `config.py` and `utils.py`. If you want exact reproduction of paper figures, set the numeric constants in `config.py` to match the paper's Table I exactly.
- Visualization server (Flask-SocketIO) is provided in `server.py`. By default `run_experiment` runs headless and uses a no-op emitter to avoid runtime monkey-patch issues; start the server separately if you want the live dashboard in `iov-frontend`.
- If you'd like, I can now:
  - Parse the PDF and update any placeholders to exact paper constants, or
  - Run the experiments to reproduce a specific figure from the paper.
