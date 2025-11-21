# tdb_a_es.py — simple (1+1)-ES for splitting a task into Sb, Sc, Sr and allocating Wb, Wr
import numpy as np
from utils import cost_total, channel_gain_thz, rate_with_power_splitting, rate_shannon
from config import WB, WR, P_VEH_W, P_RSU_W, SIGMA2

def example_fitness_from_solution(sol_vector, task_count, system_state, phi=0.5):
    """
    sol_vector: flattened [Sb,Sc,Sr,Wb,Wr] for each task
    task_count: number of tasks
    system_state: dict with info needed for rate computations (positions, distances, frequencies, etc)
    Returns: scalar cost to minimize (paper objective)
    """
    tasks = []
    for t in range(task_count):
        base = t * 5
        Sb, Sc, Sr = sol_vector[base], sol_vector[base+1], sol_vector[base+2]
        Wb = sol_vector[base+3]
        Wr = sol_vector[base+4]
        # ensure non-negative and normalised
        s = np.array([Sb, Sc, Sr], dtype=float)
        s = np.abs(s)
        if s.sum() == 0:
            s = np.array([1/3,1/3,1/3])
        s = s / s.sum()
        Sb, Sc, Sr = float(s[0]), float(s[1]), float(s[2])

        # Build task dict with minimal rate computations:
        # You should replace these distance/channel placeholders with your env's values.
        # For demo, we compute simple rates:
        # - R_ib: bus -> car using Wb
        # - R_j1j: other car -> car using THz (use frequency in system_state)
        # - R_kj: RSU -> car using Wr
        freq = system_state.get("thz_freq", 0.1e12) # 0.1 THz default from paper experiments.
        kas = system_state.get("kas", 0.0)
        d_ib = system_state.get("d_ib", 20.0)   # example distance (m)
        d_j1j = system_state.get("d_j1j", 10.0)
        d_kj = system_state.get("d_kj", 50.0)

        g_ib = channel_gain_thz(freq, d_ib, kas)
        g_j1j = channel_gain_thz(freq, d_j1j, kas)
        g_kj = channel_gain_thz(freq, d_kj, kas)

        # Interference sets omitted here; assume no interferer for demo
        gamma_ib = (P_VEH_W * g_ib) / (SIGMA2 + 1e-12)
        gamma_j1j = (P_VEH_W * g_j1j) / (SIGMA2 + 1e-12)
        gamma_kj = (P_RSU_W * g_kj) / (SIGMA2 + 1e-12)

        R_ib = rate_shannon(Wb, gamma_ib)
        R_j1j = rate_shannon(Wb, gamma_j1j)  # using Wb for V2V in demo
        R_kj = rate_shannon(Wr, gamma_kj)
        R_jik = R_ib  # for request submission simplified
        R_cloud = system_state.get("R_cloud", 1e6)

        # Fill the task dict expected by utils.cost_total
        task = {
            "Tpc": system_state.get("Tpc", 0.01),
            "Tsi": system_state.get("Tsi", 1e6),
            "Sb": Sb, "Sc": Sc, "Sr": Sr,
            "w": system_state.get("w_accept", 0),
            "R_jik": R_jik,
            "R_ib": R_ib,
            "R_j1j": R_j1j,
            "R_kj": R_kj,
            "R_cloud": R_cloud,
            "Pr_ik": system_state.get("Pr_ik", 1e6),
            "Prj": system_state.get("Prj", 1e6),
            "pj_w": P_VEH_W,
            "mass": system_state.get("mass", 1500.0),
            "vs": system_state.get("vs", 15.0),
            "ve": system_state.get("ve", 10.0),
            "server_id": "server", "car_id": "car"
        }
        tasks.append(task)

    # Call the cost helper to compute aggregated metrics
    total_delay, total_energy, cost = cost_total(phi, tasks, system_state)
    return cost

class OnePlusOneES:
    def __init__(self, task_count, bounds, mut_strength=0.05):
        # bounds: dict with keys for variables ranges
        # we'll represent solution as vector [Sb,Sc,Sr,Wb,Wr] per task flattened
        self.task_count = task_count
        self.mut = mut_strength
        # initialize parent randomly (respect constraints Sb+Sc+Sr=1 enforced per task)
        self.parent = self._random_solution(bounds)
        self.bounds = bounds

    def _random_solution(self, bounds):
        sols = []
        for _ in range(self.task_count):
            s = np.random.dirichlet([1,1,1])  # Sb,Sc,Sr
            Wb = np.random.uniform(bounds['Wb_min'], bounds['Wb_max'])
            Wr = np.random.uniform(bounds['Wr_min'], bounds['Wr_max'])
            sols.append(np.concatenate([s, [Wb, Wr]]))
        return np.concatenate(sols)

    def mutate(self, parent):
        kid = parent.copy()
        
        # Apply mutation with scale appropriate for each variable type
        for t in range(self.task_count):
            off = t * 5
            
            # 1. Mutate probability variables (Sb, Sc, Sr) - indices 0,1,2
            # These are in [0, 1], so self.mut (e.g. 0.05) is appropriate
            kid[off:off+3] += np.random.normal(scale=self.mut, size=3)
            
            # 2. Mutate bandwidth variables (Wb, Wr) - indices 3,4
            # These are in [10e6, 100e6], so we need to scale the noise
            wb_range = self.bounds['Wb_max'] - self.bounds['Wb_min']
            wr_range = self.bounds['Wr_max'] - self.bounds['Wr_min']
            
            # Scale mutation to be ~5% of the range per step (if mut=0.05)
            kid[off+3] += np.random.normal(scale=self.mut * wb_range)
            kid[off+4] += np.random.normal(scale=self.mut * wr_range)

        # re-normalize Sb/Sc/Sr per task and clip bandwidths
        for t in range(self.task_count):
            off = t*5
            s = kid[off:off+3]
            s = np.abs(s)
            s = s / (s.sum() + 1e-12)
            kid[off:off+3] = s
            kid[off+3] = np.clip(kid[off+3], self.bounds['Wb_min'], self.bounds['Wb_max'])
            kid[off+4] = np.clip(kid[off+4], self.bounds['Wr_min'], self.bounds['Wr_max'])
        return kid

    def run(self, fitness_func, iterations=1000):
        parent = self.parent
        parent_fit = fitness_func(parent)
        for i in range(iterations):
            kid = self.mutate(parent)
            kid_fit = fitness_func(kid)
            if kid_fit < parent_fit:  # lower cost better (paper defines weighted cost)
                parent, parent_fit = kid, kid_fit
            # adapt mutation strength if you like (omitted for brevity)
        self.parent = parent
        return parent, parent_fit