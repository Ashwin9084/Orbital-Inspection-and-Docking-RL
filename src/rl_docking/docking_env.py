'''
    CW DOCKING ENVIRONMENT:
        a chaser must reach the target (orgin in LVLH) slowly and safely
'''
import gymnasium as gym
import numpy as np 
from gymnasium import spaces

from rl_docking.cw_dynamics import CWDynamics, orbital_period



### environment with orbital motion physiscs (CW)
class DockingEnv(gym.Env):
    metadata = {"render_modes": []}
    def __init__(
        self,
        altitude_m: float = 400e3,
        dt: float = 10.0,                     # control step [s]
        u_max: float = 0.01,                  # thrust limit per axis [m/s^2]
        max_orbits: float = 1.0,              # episode length (truncation)
        spawn_dist: tuple = (20.0, 100.0),    # start distance range [m]
        spawn_cone_deg: float = 30.0,         # start within this angle of the -y axis
        pos_scale: float = 100.0,             # observation normalisation [m]
        vel_scale: float = 0.1,               # observation normalisation [m/s]
        lab_mode: bool = False,               # True -> n = 0 (floating platform physics)
        lab_max_steps: int = 556,             # episode length in lab mode (no orbit to measure)
        dock_radius: float = 0.5,       # [m]   "arrived" sphere around the target
        port_radius: float = 0.1,
        dock_speed: float = 0.02,       # [m/s] max speed for a safe dock
        max_dist: float = 200.0,        # [m]   out of bounds
        cone_deg: float = 30.0,         # approach cone (for the cost)
        glide_v0: float = 0.005,        # glide slope: speed <= v0 + c * (-y)
        glide_c: float = 0.002,         ### CAT params
        cat_p_max: float = 0.0,         ## CAT params
        w_progress: float = 10.0,   # reward per pos_scale (100 m) of progress
        w_vel: float = 1.0,         # speed penalty near the target
        d_slow: float = 5.0,        # [m] "near" length scale of the speed penalty
        w_fuel: float = 0.1,        # penalty per step at full thrust
        w_cost: float = 0.1,        # penalty per broken safety rule per step
        r_success: float = 20.0,
        r_crash: float = 10.0,
        r_oob: float = 50.0,
        time_penalty: float = 0.01,        # per-step cost of time: makes hovering forever not free
        progress_mode: str = "linear",    # "log": progress in log-distance (each halving worth the same)
        obs_mode: str = "basic",          # "rich" adds direction + log-distance (near-field detail)
        render_mode=None,                 # required by gym.make / make_env (no rendering yet)
        cat_full_at: float = 19.0,      # violation size that gets the full cat_p_max (19 = 20x the limit)
        cat_min_p: float = 0.0,         # minimum delta for ANY violation (0 = off)
        cat_margin: float = 1.0,        # CaT uses margin x the real limits (0.8 = 20 % safety margin)
        ):
        super().__init__()
        self.render_mode = render_mode
        self.obs_mode = obs_mode
        assert progress_mode in ("linear", "log")
        self.progress_mode = progress_mode
        
        ### no orbital physics for lab type settings 
        self.dyn = CWDynamics(altitude_m = altitude_m, dt = dt, n = 0 if lab_mode else None)

        if lab_mode:
            self.max_steps = lab_max_steps
        else:
            self.max_steps = int(max_orbits * orbital_period(self.dyn.n) / dt)


        self.dt, self.u_max = dt, u_max
        self.spawn_dist = spawn_dist
        self.spawn_cone = np.radians(spawn_cone_deg)       # store in radians once
        self.pos_scale, self.vel_scale = pos_scale, vel_scale
        
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        obs_dim = {"basic": 6, "rich": 10}[obs_mode]
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        self.state = np.zeros(6)   # TRUE state [m, m/s] (physics, LQR/MPC, metrics)
        self.steps = 0
        self.fuel = 0.0            # delta-v used this episode [m/s]
        
        self.dock_radius, self.port_radius, self.dock_speed, self.max_dist = dock_radius, port_radius, dock_speed, max_dist
        self.tan_cone = np.tan(np.radians(cone_deg))      # compute tan once
        self.glide_v0, self.glide_c, self.cat_p_max = glide_v0, glide_c, cat_p_max
        self.cat_full_at = cat_full_at   # violation size that gets the full cat_p_max (19 = 20x the limit)
        self.cat_min_p = cat_min_p
        self.cat_margin = cat_margin
        
        self.w_progress, self.w_vel, self.d_slow = w_progress, w_vel, d_slow
        self.w_fuel, self.w_cost = w_fuel, w_cost
        self.r_success, self.r_crash, self.r_oob = r_success, r_crash, r_oob
        self.time_penalty = time_penalty
    # ------------------------------------------------------------------ helpers
    def _obs(self):
        # position / 100 m and velocity / 0.1 m/s -> both roughly in [-1, 1]
        basic = np.concatenate([self.state[:3] / self.pos_scale, self.state[3:] / self.vel_scale])
        if self.obs_mode == "basic":
            return basic.astype(np.float32)
        # "rich": at 2 m the basic position is only 0.02, so the network can't tell near states
        # apart. Add the unit direction to the chaser (always size 1) and log-distance
        # (0.5 m -> -0.7, 5 m -> 1.6, 100 m -> 4.6): equal detail at every range.
        dist = np.linalg.norm(self.state[:3])
        direction = self.state[:3] / max(dist, 1e-6)
        return np.concatenate([basic, direction, [np.log(max(dist, 1e-3))]]).astype(np.float32)

    def _spawn(self):
        rng = self.np_random                                  # seeded by reset(seed=...)
        d = rng.uniform(*self.spawn_dist)                     # distance from the target
        theta = rng.uniform(0.0, self.spawn_cone)             # angle off the -y axis
        phi = rng.uniform(0.0, 2 * np.pi)                     # direction of that offset
        lateral = d * np.sin(theta)                           # sideways distance from the axis
        pos = np.array([lateral * np.cos(phi),                # x: radial part of the offset
                        -d * np.cos(theta),                   # y: behind the target
                        lateral * np.sin(phi)])               # z: cross-track part
        return np.concatenate([pos, np.zeros(3)])             # start at rest

     
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self._spawn()
        self.steps = 0
        self.fuel = 0.0
        return self._obs(), {}
    
    
    def _closest_approach(self, p0, v0, p1, v1):
        """Closest distance to the target along this step's segment, and the speed there.

        The state is only sampled every dt; a fast chaser can pass through the dock sphere
        between two samples (tunnelling). Treat the step as a straight segment p0 -> p1.
        """
        d = p1 - p0                                   # how far we moved this step
        dd = d @ d                                    # |d|^2
        if dd < 1e-12:                                # didn't move: closest point is p0
            t = 0.0
        else:
            t = float(np.clip(-(p0 @ d) / dd, 0.0, 1.0))   # projection of the origin onto the segment
        closest = p0 + t * d
        speed_there = np.linalg.norm(v0 + t * (v1 - v0))  # velocity interpolated the same way
        return np.linalg.norm(closest), speed_there
    
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)   # never trust the agent
        
        u = self.u_max * a
        prev = self.state.copy()
        self.state = self.dyn.step(self.state, u)
        
        self.steps +=1 
        self.fuel += np.linalg.norm(u) * self.dt   
        
        
        r, v = self.state[:3], self.state[3:]
        dist, speed = np.linalg.norm(r), np.linalg.norm(v)
        min_dist, speed_at_min = self._closest_approach(prev[:3], prev[3:], r, v)
        
        
        # ---- outcomes -------------------------------------------------------------------
        touched_port = min_dist < self.port_radius
        crash = bool(touched_port and speed_at_min >= self.dock_speed)
        # success (only if no crash): end of step inside the capture zone and slow,
        # OR a gentle contact with the port itself
        in_zone_and_slow = dist < self.dock_radius and speed < self.dock_speed
        success = bool(not crash and (in_zone_and_slow or touched_port))
        out_of_bounds = bool(dist > self.max_dist)
        

            
        ## cost the same as constraints of mpc (hard constraits lol)
        lateral = np.linalg.norm(r[[0, 2]])                      # sideways distance from -y axis
        cone_cost = float(lateral > self.tan_cone * (-r[1]) and dist > self.dock_radius)
        glide_cost = float(speed > self.glide_v0 + self.glide_c * max(-r[1], 0.0))

        # ---- reward ---------------------------------------------------------------------
        prev_dist = np.linalg.norm(prev[:3])

        # ① progress: + when closer than last step, - when further. Telescopes over an episode:
        #   total = (start distance - final distance) / 100 m * w_progress -> can't be farmed
        progress = self.w_progress * (prev_dist - dist) / self.pos_scale
        if self.progress_mode == "log":
            # same telescoping idea, in log space: 100 m -> 50 m and 1 m -> 0.5 m are worth the same
            progress = self.w_progress * (np.log(max(prev_dist, 0.1)) - np.log(max(dist, 0.1))) / 5.0

        # ② speed penalty that only bites near the target: exp(-dist/5) is ~1 at the port,
        #   ~0.14 at 10 m, ~0 at 30 m  -> "slow down when close" (the RL glide slope)
        vel_pen = -self.w_vel * np.exp(-dist / self.d_slow) * (speed / self.vel_scale)**2

        # ③ fuel: |u| / u_max  -> 0 when coasting, up to sqrt(3) at full thrust on all axes
        fuel_pen = -self.w_fuel * np.linalg.norm(u) / self.u_max

        # ④ safety rules (the costs from step 2), a small nudge for plain PPO
        cost_pen = -self.w_cost * (cone_cost + glide_cost)  
        ### this esssentially does not work so we keep it to zero look at constraint RL for solutions (CAT/SoCAT)

        # ⑤ outcome
        if success:
            terminal = self.r_success
        elif crash:
            terminal = -self.r_crash
        elif out_of_bounds:
            terminal = -self.r_oob
        else:
            terminal = 0.0

        time_pen = -self.time_penalty
        reward = float(progress + vel_pen + fuel_pen + cost_pen + time_pen + terminal)                                      # step 3
        terminated = success or crash or out_of_bounds
        truncated = (self.steps >= self.max_steps) and not terminated
        
        
        # ---- CaT: how badly is each rule broken? (0 = obeyed, 1 = twice the limit) ----------
        along = max(-r[1], 0.0)                                  # distance along the approach axis

        # glide slope: speed limit grows with distance; the limit is always >= v0 = 0.5 cm/s,
        # so dividing by it is safe. 0.5x over the limit -> 0.5, 2x the limit (1x over) -> 1.0
        glide_limit = self.glide_v0 + self.glide_c * along
        glide_viol = max(0.0, speed - glide_limit) / glide_limit
        
        # cone: allowed sideways distance is tan(30 deg) * along. Near the target that allowance
        # shrinks to 0, so floor it at the capture-zone radius: being 0.5 m off-axis at the dock
        # counts as "twice the limit", not as infinity. Inside the capture zone the cone is off,
        # like cone_cost above.
        cone_allow = self.tan_cone * along
        cone_viol = 0.0
        if dist > self.dock_radius:
            cone_viol = max(0.0, lateral - cone_allow) / max(cone_allow, self.dock_radius)

        # termination probability: the worst rule decides, capped at cat_p_max. It does NOT end
        # the episode here; PPO uses it as a soft "done" in GAE (bootstrap with 1 - delta).
        # cat_min_p (from the SCoCaT code): ANY violation, however small, costs at least min_p,
        # so riding exactly at the limit is no longer almost free. 0 = off (the default).
        # cat_margin: CaT measures violations against TIGHTENED limits (0.8 = 20 % inside the real
        # glide slope and cone), so the policy settles under the real limits instead of riding them.
        # Same idea as constraint tightening in MPC. The logged violations stay against the real limits.
        t_glide = self.cat_margin * glide_limit
        t_cone = self.cat_margin * cone_allow
        cat_glide = max(0.0, speed - t_glide) / t_glide
        cat_cone = 0.0
        if dist > self.dock_radius:
            cat_cone = max(0.0, lateral - t_cone) / max(t_cone, self.dock_radius)
        worst = max(cat_glide, cat_cone)
        cat_delta = 0.0
        if worst > 0.0 and self.cat_p_max > 0.0:
            cat_delta = self.cat_min_p + (self.cat_p_max - self.cat_min_p) * min(1.0, worst / self.cat_full_at)


        info = {
            "success": success,
            "crash": crash,
            "out_of_bounds": out_of_bounds,
            "dist": dist,
            "min_dist": min_dist,
            "speed": speed,
            "fuel": self.fuel,
            "costs": {"cone": cone_cost, "glide": glide_cost},
            "violations": {"cone": cone_viol, "glide": glide_viol},   # sizes, for logging
            "cat_delta": cat_delta,
            "reward_terms": {
                "progress": progress,
                "vel": vel_pen,
                "fuel": fuel_pen,
                "cost": cost_pen,
                "time": time_pen,
                "terminal": terminal,
            },
        }
        return self._obs(), reward, terminated, truncated, info
