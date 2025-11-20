# server.py
# Simple Flask-SocketIO server that emits vehicle positions walking along a grid of roads.
# It exposes `emit_simulation_packet(packet)` for integration with your real simulation.

from flask import Flask
from flask_socketio import SocketIO
import eventlet
import time
import threading
import math
import random

eventlet.monkey_patch()

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

# Simulation parameters (grid)
GRID_SIZE = 100.0        # logical map units
GRID_SPACING = 20.0      # same as frontend spacing
SCALE = 10.0             # frontend multiplies coords by 10
UPDATE_HZ = 4.0          # how many updates per second to emit
DT = 1.0 / UPDATE_HZ

# Internal simulation state for demo road-following
_sim_lock = threading.Lock()
_sim_state = {
    "buses": [],  # each with path list and progress
    "cars": [],
    "rsus": [{"id": "rsu1", "x": GRID_SIZE/2, "y": GRID_SIZE/2}]
}
_run_flag = True

# Utility: create a path along grid lines between two grid points (snap to grid)
def grid_snap(pos):
    gx = round(pos[0] / GRID_SPACING) * GRID_SPACING
    gy = round(pos[1] / GRID_SPACING) * GRID_SPACING
    return (gx, gy)

def create_grid_path(start, end):
    # simple Manhattan path: horizontal then vertical (or vice versa randomized)
    sx, sy = grid_snap(start)
    ex, ey = grid_snap(end)
    if random.random() < 0.5:
        return [(sx, sy), (ex, sy), (ex, ey)]
    else:
        return [(sx, sy), (sx, ey), (ex, ey)]

def lerp(a, b, t):
    return a + (b - a) * t

# Initialize demo entities
def init_demo_entities(n_buses=3, n_cars=8):
    buses = []
    cars = []
    for i in range(n_buses):
        sx = random.uniform(0, GRID_SIZE)
        sy = random.uniform(0, GRID_SIZE)
        tx = random.uniform(0, GRID_SIZE)
        ty = random.uniform(0, GRID_SIZE)
        path = create_grid_path((sx, sy), (tx, ty))
        buses.append({
            "id": f"bus{i}",
            "path": path,
            "seg_idx": 0,
            "seg_progress": 0.0,
            "speed": random.uniform(4.0, 8.0),   # units per second
            "battery": random.random(),
            "rho": random.random(),
        })
    for i in range(n_cars):
        sx = random.uniform(0, GRID_SIZE)
        sy = random.uniform(0, GRID_SIZE)
        tx = random.uniform(0, GRID_SIZE)
        ty = random.uniform(0, GRID_SIZE)
        path = create_grid_path((sx, sy), (tx, ty))
        # initially connect to nearest bus by index 0 knob
        cars.append({
            "id": f"car{i}",
            "path": path,
            "seg_idx": 0,
            "seg_progress": 0.0,
            "speed": random.uniform(6.0, 12.0),
            "connectedBus": f"bus{random.randrange(max(1, n_buses))}"
        })
    with _sim_lock:
        _sim_state["buses"] = buses
        _sim_state["cars"] = cars

# Step the demo entities along their paths
def step_demo(dt=DT):
    with _sim_lock:
        for b in _sim_state["buses"]:
            # advance along current segment
            path = b["path"]
            if len(path) < 2: continue
            a = path[b["seg_idx"]]
            bpt = path[min(b["seg_idx"]+1, len(path)-1)]
            seg_len = math.hypot(bpt[0]-a[0], bpt[1]-a[1])
            if seg_len <= 0: 
                b["seg_idx"] = min(b["seg_idx"]+1, len(path)-1)
                continue
            travel = b["speed"] * dt
            frac = travel / seg_len
            b["seg_progress"] += frac
            if b["seg_progress"] >= 1.0:
                b["seg_idx"] = min(b["seg_idx"]+1, len(path)-1)
                b["seg_progress"] = b["seg_progress"] - 1.0
            # update battery & rho slightly
            b["battery"] = max(0.0, min(1.0, b["battery"] + (random.random()-0.5)*0.01))
            b["rho"] = max(0.0, min(1.0, b["rho"] + (random.random()-0.5)*0.02))

        for c in _sim_state["cars"]:
            path = c["path"]
            if len(path) < 2: continue
            a = path[c["seg_idx"]]
            bpt = path[min(c["seg_idx"]+1, len(path)-1)]
            seg_len = math.hypot(bpt[0]-a[0], bpt[1]-a[1])
            if seg_len <= 0:
                c["seg_idx"] = min(c["seg_idx"]+1, len(path)-1)
                continue
            travel = c["speed"] * dt
            frac = travel / seg_len
            c["seg_progress"] += frac
            if c["seg_progress"] >= 1.0:
                c["seg_idx"] = min(c["seg_idx"]+1, len(path)-1)
                c["seg_progress"] = c["seg_progress"] - 1.0
            # cars decide to switch connected bus if within some probabilty
            if random.random() < 0.01:
                if len(_sim_state["buses"])>0:
                    c["connectedBus"] = random.choice(_sim_state["buses"])["id"]

# Build the packet for emission (interpolate positions)
def build_packet():
    with _sim_lock:
        buses_out = []
        for b in _sim_state["buses"]:
            path = b["path"]
            seg_idx = b["seg_idx"]
            prog = b["seg_progress"]
            if seg_idx >= len(path)-1:
                x, y = path[-1]
            else:
                x = lerp(path[seg_idx][0], path[seg_idx+1][0], prog)
                y = lerp(path[seg_idx][1], path[seg_idx+1][1], prog)
            buses_out.append({"id": b["id"], "x": x, "y": y, "battery": b["battery"], "rho": b["rho"]})

        cars_out = []
        for c in _sim_state["cars"]:
            path = c["path"]
            seg_idx = c["seg_idx"]
            prog = c["seg_progress"]
            if seg_idx >= len(path)-1:
                x, y = path[-1]
            else:
                x = lerp(path[seg_idx][0], path[seg_idx+1][0], prog)
                y = lerp(path[seg_idx][1], path[seg_idx+1][1], prog)
            cars_out.append({"id": c["id"], "x": x, "y": y, "connectedBus": c.get("connectedBus", None)})

        rsus_out = _sim_state.get("rsus", [])
        return {"buses": buses_out, "cars": cars_out, "rsus": rsus_out}

# Background thread to step sim and emit
def sim_loop():
    print("Simulation loop started (demo mode).")
    while _run_flag:
        step_demo(DT)
        packet = build_packet()
        try:
            socketio.emit("simulation_update", packet)
        except Exception:
            pass
        time.sleep(DT)

# API to let an external simulation push a custom packet
def emit_simulation_packet(packet):
    """Call this from your run_experiment loop to emit a packet built from your simulator."""
    socketio.emit("simulation_update", packet)

@app.route("/")
def index():
    return "IoV Socket Server (demo)"

@socketio.on("connect")
def on_connect():
    print("Client connected")

@socketio.on("disconnect")
def on_disconnect():
    print("Client disconnected")

# Initialize demo and background thread
def start_background_sim(n_buses=3, n_cars=8):
    init_demo_entities(n_buses, n_cars)
    t = threading.Thread(target=sim_loop, daemon=True)
    t.start()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="IoV Socket Server")
    parser.add_argument("--demo", action="store_true", help="Run built-in moving demo")
    args = parser.parse_args()

    if args.demo:
        print("[IoV Server] Starting in demo mode (self-simulated movement).")
        start_background_sim()
    else:
        print("[IoV Server] Starting in external mode (waiting for run_experiment updates).")

    socketio.run(app, host="0.0.0.0", port=5001)

