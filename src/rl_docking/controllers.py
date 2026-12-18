"""Classical baselines for CW docking, and a common closed-loop simulator + metrics.

Every controller is just a callable: u = controller(state), with u a thrust
acceleration (3,) in m/s^2. The same simulate() is used for LQR, MPC and later
for the RL agents, so the numbers are directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are

from rl_docking.cw_dynamics import CWDynamics, delta_v
import cvxpy as cp


class LQRController:
    """Infinite-horizon discrete LQR: minimise sum_k s'Qs + u'Ru  ->  u = -K s.

    K comes from the discrete algebraic Riccati equation (DARE):
        P = Ad'P Ad - Ad'P Bd (R + Bd'P Bd)^-1 Bd'P Ad + Q
        K = (R + Bd'P Bd)^-1 Bd'P Ad
    P is the 'cost-to-go' matrix: s'Ps is the total future cost from state s
    under the optimal policy (it is the value function, V(s) = s'Ps, in RL terms).
    """

    def __init__(self, dyn: CWDynamics, Q: np.ndarray, R: np.ndarray, u_max: float | None = None):
        self.P = solve_discrete_are(dyn.Ad, dyn.Bd, Q, R)
        BtP = dyn.Bd.T @ self.P
        self.K = np.linalg.solve(R + BtP @ dyn.Bd, BtP @ dyn.Ad)  # (3, 6)
        self.u_max = u_max  # optional per-axis clip (what a real thruster would do)

    def __call__(self, s: np.ndarray) -> np.ndarray:
        u = -self.K @ s
        if self.u_max is not None:
            u = np.clip(u, -self.u_max, self.u_max)
        return u


def bryson(max_pos: float, max_vel: float, max_u: float) -> tuple[np.ndarray, np.ndarray]:
    """Bryson's rule: weight = 1 / (largest acceptable value)^2, so all terms are O(1)."""
    Q = np.diag([1 / max_pos**2] * 3 + [1 / max_vel**2] * 3)
    R = np.eye(3) / max_u**2
    return Q, R


TAN_CONE = np.tan(np.radians(30))
class MPCController:
    "Closed Loop MPC solver lessgo"
    def __init__(self, dyn, n_total, u_max, h_min = 10, v0=0.005, c=0.002, cache = False):
        self.dyn = dyn
        self.n_total = n_total
        self.u_max = u_max
        self.k = 0 
        self.n_fail = 0
        self.h_min = h_min
        self.v0 = v0
        self.c = c
        
        ### just to make it faster across different evals
        self._cache = {}
        self.cache = cache
        
    def _build(self, H):
        X = cp.Variable((H + 1, 6))
        U = cp.Variable((H, 3))
        s_param = cp.Parameter(6)
        cons = [X[0] == s_param]                                        # start where we REALLY are
        cons += [X[j + 1] == self.dyn.Ad @ X[j] + self.dyn.Bd @ U[j] for j in range(H)]
        cons += [cp.abs(U) <= self.u_max,                         # thruster limit
                X[H] == 0]                                       # at target, at rest, on time
        
        lateral = cp.norm(X[1:, [0,2]], axis=1) ##-> (H,) sqrt(x² + z²) per row
        cons +=[lateral <=TAN_CONE * (-X[1:, 1])]
        speed = cp.norm(X[1:, 3:], axis=1)         #  -> (H,) |v| per row
        cons += [speed <= self.v0 + self.c * (-X[1:, 1])]
        fuel = cp.sum(cp.norm(U, 2, axis=1)) * self.dyn.dt
        prob = cp.Problem(cp.Minimize(fuel), cons)
        return prob, s_param, U    
    
    def reset(self):
        self.k = 0
        self.n_fail = 0
        
    def __call__(self, s):
        ## this is the horizon, time left: the deadline is fixed
        H = max(self.n_total - self.k, self.h_min)
        if  self.cache:
            if H not in self._cache: ## jsut to make it faster for eval across runs
                self._cache[H] = self._build(H)
                prob, s_param, U = self._cache[H]
            else: 
                prob, s_param, U = self._cache[H]
        else:   
            # 2. same problem as the open-loop script, but from the CURRENT state s, over H steps
            X = cp.Variable((H + 1, 6))
            U = cp.Variable((H, 3))
            s_param = cp.Parameter(6)
            cons = [X[0] == s_param]                                        # start where we REALLY are
            cons += [X[j + 1] == self.dyn.Ad @ X[j] + self.dyn.Bd @ U[j] for j in range(H)]
            cons += [cp.abs(U) <= self.u_max,                         # thruster limit
                    X[H] == 0]                                       # at target, at rest, on time
            
            lateral = cp.norm(X[1:, [0,2]], axis=1) ##-> (H,) sqrt(x² + z²) per row
            cons +=[lateral <=TAN_CONE * (-X[1:, 1])]
            speed = cp.norm(X[1:, 3:], axis=1)         #  -> (H,) |v| per row
            cons += [speed <= self.v0 + self.c * (-X[1:, 1])]
            fuel = cp.sum(cp.norm(U, 2, axis=1)) * self.dyn.dt
            prob = cp.Problem(cp.Minimize(fuel), cons)

        # 3. solve
        s_param.value = s
        prob.solve()
        self.k += 1
        
        ## no valid plan
        if prob.status not in ("optimal", "optimal_inaccurate"):
            self.n_fail +=1
            return np.zeros(3) ## do nothign instead of crashing\\
                
        return U.value[0] ## we are returnign on the first action
    


# ------------------------------------------------------------ closed loop
@dataclass
class Result:
    states: np.ndarray  # (T+1, 6)
    controls: np.ndarray  # (T, 3)
    dt: float
    docked: bool
    t_dock: float  # seconds, nan if not docked

    def metrics(self, u_max: float, cone_deg: float = 30.0) -> dict:
        r = self.states[:, :3]
        rng = np.linalg.norm(r, axis=1)
        lateral = np.linalg.norm(r[:, [0, 2]], axis=1)
        # approach cone: stay within cone_deg of the -y axis (behind the target)
        outside = (lateral > np.tan(np.radians(cone_deg)) * (-r[:, 1])) & (rng > 0.5)
        return {
            "docked": self.docked,
            "t_dock_min": self.t_dock / 60,
            "delta_v_cm_s": 100 * delta_v(self.controls, self.dt),
            "peak_u_mm_s2": 1000 * np.abs(self.controls).max(),
            "thrust_violation_%": 100 * float((np.abs(self.controls) > u_max * 1.0001).any(axis=1).mean()),
            "cone_violation_%": 100 * float(outside.mean()),
            "max_lateral_m": float(lateral.max()),
        }


def simulate(
    controller,
    dyn: CWDynamics,
    s0: np.ndarray,
    max_time: float,
    dock_pos: float = 0.1,
    dock_vel: float = 0.01,
) -> Result:
    """Run controller in closed loop until docked (|r| < dock_pos and |v| < dock_vel) or timeout."""
    s = np.asarray(s0, dtype=float)
    states, controls = [s], []
    for k in range(int(max_time / dyn.dt)):
        if np.linalg.norm(s[:3]) < dock_pos and np.linalg.norm(s[3:]) < dock_vel:
            return Result(np.array(states), np.array(controls).reshape(-1, 3), dyn.dt, True, k * dyn.dt)
        u = controller(s)
        s = dyn.step(s, u)
        states.append(s)
        controls.append(u)
    return Result(np.array(states), np.array(controls).reshape(-1, 3), dyn.dt, False, np.nan)
