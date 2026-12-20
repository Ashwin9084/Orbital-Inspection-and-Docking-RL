'''
6 DOF docking env, from mujuco based physics engine 
a chaser must bring its docking port to the target's port, slowly, lined up and turning with it.
    Physics: mj_docking.LVLHDocking (MuJoCo, CW forces, rotating-frame correction).
'''
import gymnasium as gym
import numpy as np 
from gymnasium import spaces

from rl_docking import attitude as att
from rl_docking.mj_docking import LVLHDocking
from rl_docking.inspection import FACE_NORMALS, Inspector



OMEGA_SCALE = 0.1 ## rad/s

# The DOCKED orientation relative to the target: the chaser's port axis (+x) must point into the
# target's port, i.e. along target +y (the target's port faces -y). A 90 deg turn about z maps
# chaser +x onto target +y, and leaves z on z (that fixes the roll).
Q_DOCK = att.quat_from_axis_angle([0.0, 0.0, 1.0], np.pi / 2)


def wrap_dist(p, e, r):
    """Length of the shortest path from p to e that stays outside a ball of radius r at the origin
    (the string pulled tight round a ball, as in _around_dist, but to any end point e)."""
    dp, de = max(np.linalg.norm(p), r), max(np.linalg.norm(e), r)
    phi = np.arccos(np.clip(p @ e / max(np.linalg.norm(p) * np.linalg.norm(e), 1e-12), -1.0, 1.0))
    a_p, a_e = np.arccos(r / dp), np.arccos(r / de)
    if phi <= a_p + a_e:                                  # the straight line clears the ball
        return float(np.linalg.norm(p - e))
    return float(np.sqrt(dp**2 - r**2) + np.sqrt(de**2 - r**2) + r * (phi - a_p - a_e))


def wrap_dir(p, e, r):
    """Unit vector along the first leg of that path: straight at e if the line clears the ball,
    otherwise at the tangent point on e's side (as in _safe_dir)."""
    dp = np.linalg.norm(p)
    p_hat = p / max(dp, 1e-9)
    e_hat = e / max(np.linalg.norm(e), 1e-9)
    w = e_hat - (e_hat @ p_hat) * p_hat                   # "go round" direction, towards e's side
    if np.linalg.norm(w) < 1e-6:
        w = np.cross(p_hat, [0.0, 0.0, 1.0])
        if np.linalg.norm(w) < 1e-6:
            w = np.cross(p_hat, [0.0, 1.0, 0.0])
    w = w / np.linalg.norm(w)
    if dp <= r:
        return w                                          # inside the ball: slide round it
    phi = np.arccos(np.clip(p_hat @ e_hat, -1.0, 1.0))
    a_p, a_e = np.arccos(r / dp), np.arccos(r / max(np.linalg.norm(e), r))
    if phi <= a_p + a_e:
        v = e - p
        return v / max(np.linalg.norm(v), 1e-9)
    tangent = r * (np.cos(a_p) * p_hat + np.sin(a_p) * w)
    v = tangent - p
    return v / np.linalg.norm(v)



class Docking6dofEnv(gym.Env):
    metadata = {"render_modes":[]}
    
    def __init__(
        self, 
        dt: float = 1.0,
        max_steps: int = 2000, ## roughly 33 mins enought for the glide slop to dock properly
        u_max: float = 0.01,
        tau_max: float = 0.1,
        spawn_dist: tuple = (10.0, 30.0),
        spawn_cone_deg: float = 30.0,         # start within this angle of the approach axis
        start_att_deg: float = 30.0,          # start up to this far from the docked orientation
        target_spin: float = 0.0,             # 0 = target held still in LVLH (like a station)
        pos_scale: float = 30.0,              # observation normalisation [m]
        vel_scale: float = 0.1,               # observation normalisation [m/s]
        render_mode=None,
        # ---- docking rules (stage 2) ----
        dock_pos_tol: float = 0.1,            # [m]   port centres this close (sideways) at contact
        dock_speed: float = 0.02,             # [m/s] closing speed limit at contact, same as 3-DoF
        dock_att_deg: float = 5.0,            # [deg] attitude error limit at contact
        dock_omega: float = 0.01,             # [rad/s] relative spin limit at contact
        max_dist: float = 60.0,               # [m]   out of bounds (port to port)
        # ---- reward (stage 2) ----
        w_progress: float = 10.0,             # per pos_scale (30 m) of distance removed
        w_att: float = 10 / np.pi,            # per radian of attitude error removed (pointing env)
        w_fuel: float = 0.01,                 # per step at full thrust (|force| / max)
        w_torque: float = 0.01,               # per step at full torque on one axis (pointing env)
        r_success: float = 20.0,
        r_crash: float = 10.0,
        r_oob: float = 50.0,
        # ---- approach rules + CaT (stage 3), as in the 3-DoF env, along the port axis ----
        cone_deg: float = 30.0,               # approach cone half-angle around the port axis
        glide_v0: float = 0.005,              # glide slope: speed <= v0 + c * (distance along the axis)
        glide_c: float = 0.002,
        cat_p_max: float = 0.0,               # 0 = CaT off (plain PPO)
        cat_full_at: float = 19.0,            # violation size that gets the full cat_p_max
        cat_min_p: float = 0.0,               # minimum delta for ANY violation (0 = off)
        cat_margin: float = 1.0,              # CaT uses margin x the real limits (0.8 = 20 % inside)
        # ---- starts outside the cone, keep-out and zoned rules (all off by default) ----
        spawn_min_deg: float = 0.0,           # start at least this far from the approach axis (180 = behind)
        keep_out: bool = False,               # True: touching the target's body anywhere but the port is a crash
        rule_zone: float = None,              # [m] cone + glide slope only apply in front of the port and
                                              # closer than this; None = everywhere (the original rules)
    
        progress_mode: str = "straight",   # "around": measure progress along the safe path around the target
        keep_r: float = 3.0,               # [m] keep-out ball for "around": clears the cube corner (1.73 m)
                                   #     plus the chaser's reach (0.76 m)   
        guide_obs: bool = False,
        w_time: float = 0.0,
        
        inspect: bool = False,            # True: the camera must see the whole target before a dock counts
        inspect_required: float = 1.0,    # fraction of the surface to see first (the curriculum ramps 0 -> 1)
        w_inspect: float = 5.0,           # total bonus for seeing the whole surface (spread over the points)
        inspect_range: float = 15.0,      # [m] the camera sees nothing further away than this
        view_dist: float = 6.0,           # [m] while inspecting, progress and the arrow lead to a spot this far
                                          #     out from the centre of the face to look at next
        start_speed: float = 0.0,         # [m/s] start moving in a random direction, up to this fast (0 = at rest)
        start_spin: float = 0.0,          # [rad/s] start turning about a random axis, up to this fast
                                          #     (both: the state an inspector hands over to a docking agent)
        start_states: str = None,         # .npz of saved chaser states (pos, vel, q, omega; still target) to
        start_states_frac: float = 0.0,   #     start from, with this probability (e.g. an inspector's handovers)
        view_spin_max: float = None,      # [rad/s] motion blur: the camera sees nothing while the chaser turns
                                          #     faster than this (None = off)
        inspect_speed_max: float = None,  # [m/s] while inspecting, within inspect_speed_zone of the target:
                                          #     a speed limit, enforced by CaT (cat_p_max > 0); None = off
        inspect_speed_zone: float = 15.0, # [m] from the target's centre
        inspect_dwell: float = 0.0,       # [s] a point counts as seen only once it has been in view this long
                                          #     without a break (steady: motion blur breaks it); 0 = at once
        handover_speed: float = None,     # [m/s] the inspection counts as done only once every point has
                                          #     been seen AND the chaser is slower than this (calm handover)
        auto_point: bool = False,         # while inspecting: a pointing controller, not the agent, turns the
                                          #     chaser (camera on the target, slowly); the agent only translates
        point_rate: float = 0.04,         # [rad/s] the pointing controller's top turn rate
        point_gain: float = 8.0,          # rate-loop gain (torque fraction per rad/s of rate error)
        w_steady: float = 0.0,            # while inspecting: reward per rad/s of spin removed (telescopes, so
                                          #     it pays at most the spin there was; 0 = off)
        inspect_only: bool = False,       # True: the episode is the inspection alone: it succeeds when the
                                          #     inspection is complete, and touching the target at all
                                          #     (port included) is a crash. A docking agent takes over after.
    ):
        super().__init__()
        self.render_mode = render_mode
        self.sim = LVLHDocking(dt=dt)          # builds the MuJoCo model once; reset only sets the state
        self.dt, self.max_steps = dt, max_steps
        self.u_max, self.tau_max = u_max, tau_max
        self.spawn_dist = spawn_dist
        self.spawn_cone = np.radians(spawn_cone_deg)
        self.spawn_min = np.radians(spawn_min_deg)
        self.keep_out, self.rule_zone = keep_out, rule_zone
        self.start_att = np.radians(start_att_deg)
        self.target_spin = target_spin
        self.moving = target_spin > 0
        self.pos_scale, self.vel_scale = pos_scale, vel_scale
        self.guide_obs = guide_obs
        self.w_time = w_time
        
        ## Initialization for the inspector
        self.inspect, self.inspect_required = inspect, inspect_required
        self.w_inspect = w_inspect
        self.inspector = Inspector(half=self.sim.target_half, r_max=inspect_range) if inspect else None
        self.view_dist = view_dist
        self.start_speed, self.start_spin = start_speed, start_spin
        self.start_states = dict(np.load(start_states)) if start_states else None
        self.start_states_frac = start_states_frac
        self.inspect_only = inspect and inspect_only
        self.w_steady = w_steady
        self.auto_point, self.point_rate, self.point_gain = auto_point, point_rate, point_gain
        self.inspect_speed_max, self.inspect_speed_zone = inspect_speed_max, inspect_speed_zone
        self.handover_speed = handover_speed
        self.inspect_dwell = inspect_dwell
        self.prev_spin = 0.0
        self.view_spin_max = view_spin_max
        self.goal_face = None                 # face (index) the chaser is sent to look at; None = go and dock
        
        
        # 6 actions: force (3) then torque (3), both in the CHASER body frame, in [-1, 1]
        self.action_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        # obs: position (3) + velocity (3) + direction (3) + log-distance (1)  [translation, "rich"]
        #      + attitude error, canonical quaternion (4) + relative spin (3)   [attitude]
        #      + target spin seen from the chaser (3), moving target only
        n_obs = 17 + (3 if self.moving else 0) + (3 if self.guide_obs else 0) + (4 if self.inspect else 0)        
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)
        self.steps = 0
        
        self.fuel = 0.0
        self.dock_pos_tol, self.dock_speed = dock_pos_tol, dock_speed
        self.dock_att, self.dock_omega = np.radians(dock_att_deg), dock_omega
        self.max_dist = max_dist
        self.w_progress, self.w_att, self.w_fuel, self.w_torque = w_progress, w_att, w_fuel, w_torque
        self.r_success, self.r_crash, self.r_oob = r_success, r_crash, r_oob
        
        self.tan_cone = np.tan(np.radians(cone_deg))
        self.glide_v0, self.glide_c = glide_v0, glide_c
        self.cat_p_max, self.cat_full_at = cat_p_max, cat_full_at
        self.cat_min_p, self.cat_margin = cat_min_p, cat_margin     
        
        self.progress_mode, self.keep_r = progress_mode, keep_r
        
        

    def _goal_quat(self):
        return att.quat_mul(self.sim.q_t, Q_DOCK) ## THIS IS THE GOAL
    
    def _rel_port(self):
        """Position and velocity of the chaser's port relative to the target's port, in the goal frame.
        Velocity is "as seen by the target": 0 when the chaser moves rigidly with the target's port."""
        s = self.sim
        Rc, Rt = att.quat_to_matrix(s.q_c), att.quat_to_matrix(s.q_t)
        G = Rt @ att.quat_to_matrix(Q_DOCK)               # goal frame -> LVLH
        wc = Rc @ s.omega_c                               # chaser spin (rel. LVLH) in LVLH axes
        wt = Rt @ s.omega_t                               # target spin (rel. LVLH) in LVLH axes
        pc = s.pos + Rc @ s.chaser_port_body              # chaser port, LVLH
        pt = Rt @ s.target_port_body                      # target port, LVLH (target centre = origin)
        vc = s.vel + np.cross(wc, pc - s.pos)             # velocity of the chaser's port point
        vt = np.cross(wt, pt)                             # velocity of the target's port point
        r = pc - pt
        # d/dt (G^T r) = G^T (dr/dt) - w_t x (G^T r): subtract the frame's own turning
        r_g = G.T @ r
        v_g = G.T @ (vc - vt) - np.cross(G.T @ wt, r_g)
        return r_g, v_g

    def _att_error(self):
        """Canonical quaternion error: 'undo the goal, then apply q'. Identity = lined up."""
        return att.canonical(att.quat_mul(att.quat_conj(self._goal_quat()), self.sim.q_c))

    def _omega_t_in_chaser(self):
        s = self.sim
        return att.quat_to_matrix(s.q_c).T @ att.quat_to_matrix(s.q_t) @ s.omega_t

    def _omega_rel(self):
        # Both rates are relative to LVLH; the LVLH rotation n cancels in the difference,
        # so this is also the true (inertial) relative spin.
        return self.sim.omega_c - self._omega_t_in_chaser()

    def _obs(self):
        r_g, v_g = self._rel_port()
        dist = np.linalg.norm(r_g)
        direction = r_g / max(dist, 1e-6)
        parts = [r_g / self.pos_scale, v_g / self.vel_scale, direction, [np.log(max(dist, 1e-3))],
                 self._att_error(), self._omega_rel() / OMEGA_SCALE]
        if self.moving:
            parts.append(self._omega_t_in_chaser() / OMEGA_SCALE)
            
        if self.guide_obs:
            vp = self._view_point()
            if vp is None:
                parts.append(self._safe_dir(r_g))
            else:   # inspecting: the safe path to the next viewing spot instead of to the port
                parts.append(wrap_dir(r_g - self._centre_g(), vp - self._centre_g(), self.keep_r))
            
        if self.inspect:
            s = self.sim
            G = att.quat_to_matrix(s.q_t) @ att.quat_to_matrix(Q_DOCK)   # goal frame -> LVLH
            look = (np.zeros(3) if self.goal_face is None                # zeros = done, go and dock
                    else G.T @ att.quat_to_matrix(s.q_t) @ FACE_NORMALS[self.goal_face])
            parts += [[self.inspector.coverage], look]
            
        return np.concatenate(parts).astype(np.float32)

    def _hits_body(self, r_g):  # r_g kept for the call site; the check uses the chaser's centre
        """True if the chaser's box overlaps the target's box, except face-on at the port.

        Both bodies are treated as spheres around their boxes' centres (radius = half-diagonal of
        the chaser), checked against the target's box. Face-on approaches (in front of the port
        face and within the face) are left to the contact rule, so docking itself is not a crash.
        """
        s = self.sim
        Rt = att.quat_to_matrix(s.q_t)
        c = Rt.T @ s.pos                                  # chaser centre in the target's body frame (target at origin)
        reach = np.linalg.norm(s.chaser_half)             # chaser's bounding radius
        gap = np.linalg.norm(np.maximum(np.abs(c) - s.target_half, 0.0))
        # face-on: the chaser's centre is in front of the port face and within its width
        ahead = c @ s.target_port_axis                    # distance along the port's outward axis
        beside = np.linalg.norm(c - ahead * s.target_port_axis)
        face_on = ahead > np.abs(s.target_port_body).max() and beside < s.target_half.min()
        return bool(gap < reach and not face_on)




    ### step 1 towards inspection
    def _around_dist(self, r_g):
        """Length of the shortest safe path from the chaser's port to the target's port, in the goal frame.

            The target (a 2 m cube plus room for the chaser) is treated as a keep-out ball of radius
            self.keep_r around its centre. The path must go around that ball to an ENTRY point on the
            port axis, r out in front of the target's centre, then straight in to the port.
            In front of the port, close in, it is just the straight-line distance (unchanged reward).
        """
        centre = -att.quat_to_matrix(Q_DOCK).T @ self.sim.target_port_body
        r = self.keep_r  ## keep our radius
        
        entry = centre + np.array([-r, 0.0, 0.0])
        d_entry = np.linalg.norm(entry)                      # straight distance entry -> port


        # 1) Final approach: closer to the port than the entry point -> straight-line distance,
        #    exactly the progress term you have now (so docking behaviour does not change).
        if np.linalg.norm(r_g) <= d_entry:
            return float(np.linalg.norm(r_g))

        # 2) Otherwise: shortest path from the chaser to the entry point that does not cut through
        #    the ball. Work relative to the ball's centre.
        p, e = r_g - centre, entry - centre
        # If the chaser is inside the ball (it is about to hit the target, or grazing it), treat it as
        # on the surface: no tangent segment. arccos would otherwise get a value > 1.
        dp, de = max(np.linalg.norm(p), r), max(np.linalg.norm(e), r)

        # phi: angle at the centre between "towards the chaser" and "towards the entry point".
        phi = np.arccos(np.clip(p @ e / (np.linalg.norm(p) * np.linalg.norm(e)), -1.0, 1.0))
        # a_p, a_e: angle at the centre between a point and where its tangent line touches the ball
        # (right triangle: centre - point - touch point, with the right angle at the touch point).
        a_p, a_e = np.arccos(r / dp), np.arccos(r / de)      # a_e = 0: the entry point is ON the ball

        if phi <= a_p + a_e:
            # The straight line to the entry point clears the ball: just fly straight there.
            wrap = np.linalg.norm(r_g - entry)
        else:
            # Blocked: tangent from the chaser to the ball + arc along the ball + tangent to the entry
            # point (zero here). The classic "string pulled tight around a ball" length.
            wrap = np.sqrt(dp**2 - r**2) + np.sqrt(de**2 - r**2) + r * (phi - a_p - a_e)

        return float(wrap + d_entry)                         # + the straight final leg entry -> port

    # a helper used in BOTH reset() and step()
    def _progress_dist(self, r_g):
        vp = self._view_point()
        if vp is not None:    # inspecting: progress = getting closer to the next viewing spot (round the target)
            return wrap_dist(r_g - self._centre_g(), vp - self._centre_g(), self.keep_r)
        return self._around_dist(r_g) if self.progress_mode == "around" else float(np.linalg.norm(r_g))

    def _centre_g(self):
        """The target's centre, in the goal frame (relative to the target's port)."""
        return -att.quat_to_matrix(Q_DOCK).T @ self.sim.target_port_body

    def _update_goal_face(self):
        """Pick the face to look at next. Keep the current one until it is fully seen (so the goal does
        not flip between equally unseen faces as the chaser moves); None once the inspection is complete."""
        if self._inspected():
            self.goal_face = None
        elif self._all_seen():
            pass                # everything seen, still slowing down for the handover: keep the goal
        elif self.goal_face is None or self.inspector.face_coverage[self.goal_face] >= 1.0:
            Rt = att.quat_to_matrix(self.sim.q_t)
            n = self.inspector.next_face(self._camera()[0], Rt)
            self.goal_face = int(np.argmax(FACE_NORMALS @ Rt.T @ n))

    def _view_point(self):
        """Goal-frame position of the viewing spot: view_dist out from the target's centre along the goal
        face's outward normal. None when not inspecting (then progress leads to the port as before)."""
        if not self.inspect or self.goal_face is None:
            return None
        s = self.sim
        Rt = att.quat_to_matrix(s.q_t)
        G = Rt @ att.quat_to_matrix(Q_DOCK)
        vp = self.view_dist * (Rt @ FACE_NORMALS[self.goal_face])    # LVLH, target centre at the origin
        return G.T @ (vp - Rt @ s.target_port_body)
    
    def _safe_dir(self, r_g):
        """Unit vector, in the goal frame, along the shortest safe path to the port.

        The same route as _around_dist: round the keep-out ball (radius self.keep_r around the target's
        centre) to the entry point on the port axis, then straight in. The policy sees where "around" is,
        instead of having to work it out from the port's direction (AFRL inspection papers do the same:
        their observation includes the direction to the largest unseen part of the target).
        """
        centre = -att.quat_to_matrix(Q_DOCK).T @ self.sim.target_port_body    # (1, 0, 0) for our cube
        r = self.keep_r
        entry = centre + np.array([-r, 0.0, 0.0])                             # on the ball, on the port axis
        dist = np.linalg.norm(r_g)

        # 1) Final approach (closer than the entry point): straight at the port.
        if dist <= np.linalg.norm(entry):
            return -r_g / max(dist, 1e-9)

        # Work relative to the ball's centre: p = towards the chaser, e = towards the entry point.
        p, e = r_g - centre, entry - centre
        dp = np.linalg.norm(p)
        p_hat, e_hat = p / dp, e / np.linalg.norm(e)

        # w: the "go round" direction. Perpendicular to p_hat, in the plane of the chaser, the centre and
        # the entry point, on the entry point's side (Gram-Schmidt: e_hat minus its part along p_hat).
        w = e_hat - (e_hat @ p_hat) * p_hat
        if np.linalg.norm(w) < 1e-6:
            # Exactly behind on the axis: every way round is equally short, so pick one, consistently.
            w = np.cross(p_hat, [0.0, 0.0, 1.0])
            if np.linalg.norm(w) < 1e-6:
                w = np.cross(p_hat, [0.0, 1.0, 0.0])
        w = w / np.linalg.norm(w)

        # 2) Inside the ball (too close to the target): slide round its surface, towards the entry side.
        if dp <= r:
            return w

        # 3) Can the chaser see the entry point past the ball? Same test as _around_dist (a_e = 0 here,
        #    because the entry point is on the ball). Yes: fly straight to the entry point.
        phi = np.arccos(np.clip(p_hat @ e_hat, -1.0, 1.0))
        a_p = np.arccos(r / dp)                       # angle at the centre between p and the tangent point
        if phi <= a_p:
            v = entry - r_g
            return v / np.linalg.norm(v)

        # 4) Blocked: aim at the tangent point, where a line from the chaser just touches the ball,
        #    turned a_p from p_hat towards w. Flying there is the first straight leg of the safe path.
        tangent = centre + r * (np.cos(a_p) * p_hat + np.sin(a_p) * w)
        v = tangent - r_g 
        
        return v / np.linalg.norm(v)

    ## some helpers for inspection
    def _camera(self):
        """Camera position (relative to the target centre) and viewing direction, both in LVLH.
        The camera sits at the chaser's docking port and looks along the port axis."""
        s = self.sim
        Rc = att.quat_to_matrix(s.q_c)
        return s.pos + Rc @ s.chaser_port_body, Rc @ s.chaser_port_axis

    def _point_torque(self):
        """Pointing controller: turn the camera axis towards the target centre at up to point_rate,
        with no roll about the camera axis. Returns the torque action (3, in [-1, 1], body frame)."""
        s = self.sim
        Rc = att.quat_to_matrix(s.q_c)
        c, _ = self._camera()
        d = Rc.T @ (-c / max(np.linalg.norm(c), 1e-9))           # target direction, body frame
        axis = s.chaser_port_axis / np.linalg.norm(s.chaser_port_axis)
        e = np.cross(axis, d)                                    # turn axis * sin(error)
        ang = np.arctan2(np.linalg.norm(e), axis @ d)
        n = e / np.linalg.norm(e) if np.linalg.norm(e) > 1e-9 else np.zeros(3)
        w_des = n * min(self.point_rate, 0.5 * ang)
        return np.clip(self.point_gain * (w_des - s.omega_c), -1.0, 1.0)

    def _blurred(self):
        """Motion blur: turning too fast for the camera to make anything out."""
        return self.view_spin_max is not None and float(np.linalg.norm(self.sim.omega_c)) > self.view_spin_max

    def _all_seen(self):
        return (not self.inspect) or self.inspector.complete(self.inspect_required)

    def _inspected(self):
        """Inspection done: everything seen, and (with handover_speed) the chaser has slowed down."""
        calm = self.handover_speed is None or float(np.linalg.norm(self.sim.vel)) < self.handover_speed
        return self._all_seen() and calm

    def _cam_err(self):
        """[rad] Angle between where the camera looks and the target's centre. 0 = looking right at it."""
        c, axis = self._camera()
        to_target = -c / max(np.linalg.norm(c), 1e-9)          # target centre is the LVLH origin
        return float(np.arccos(np.clip(axis @ to_target, -1.0, 1.0)))

    def _err(self):
        """The attitude error the reward works on: camera on the target while inspecting, the docking
        attitude once inspection is done (or when inspection is off)."""
        if self._inspected():
            return att.attitude_error_angle(att.IDENTITY, self._att_error())
        return self._cam_err()
    
    

    
    # ------------------------------------------------------------------ reset
    def _random_axis(self):
        a = self.np_random.normal(size=3)
        return a / np.linalg.norm(a)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng, s = self.np_random, self.sim

        # target: still in LVLH (identity, like a station), or a random orientation + torque-free tumble
        if self.moving:
            q_t = att.quat_normalize(rng.normal(size=4))
            w_t_inertial = self._random_axis() * rng.uniform(0.0, self.target_spin)
            w_t = w_t_inertial - att.quat_to_matrix(q_t).T @ s.Omega   # the sim stores LVLH-relative rates
        else:
            q_t, w_t = att.IDENTITY.copy(), np.zeros(3)

        # chaser port: d metres in front of the target's port, within the cone (goal frame, axis -x)
        d = rng.uniform(*self.spawn_dist)
        theta = rng.uniform(self.spawn_min, self.spawn_cone)
        phi = rng.uniform(0.0, 2 * np.pi)
        r_g = d * np.array([-np.cos(theta), np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi)])

        # chaser orientation: the goal, turned by a random rotation of up to start_att
        q_goal = att.quat_mul(q_t, Q_DOCK)
        q_c = att.quat_mul(q_goal, att.quat_from_axis_angle(self._random_axis(), rng.uniform(0, self.start_att)))

        # place the chaser's CENTRE so that its port lands on r_g
        Rt, Rc = att.quat_to_matrix(q_t), att.quat_to_matrix(q_c)
        G = Rt @ att.quat_to_matrix(Q_DOCK)
        port = Rt @ s.target_port_body + G @ r_g
        pos = port - Rc @ s.chaser_port_body

        # start "at rest relative to the target": moving and turning with it (zero for a still target)
        wt_lvlh = Rt @ w_t
        vel = np.cross(wt_lvlh, pos)
        w_c = Rc.T @ wt_lvlh
        if self.start_speed > 0:
            vel = vel + self._random_axis() * rng.uniform(0.0, self.start_speed)
        if self.start_spin > 0:
            w_c = w_c + self._random_axis() * rng.uniform(0.0, self.start_spin)
        s.set_state(pos, vel, q_c, w_c, q_t=q_t, omega_t=w_t, inertial=False)
        if self.start_states is not None and not self.moving and rng.random() < self.start_states_frac:
            k = rng.integers(len(self.start_states["pos"]))
            st = self.start_states
            s.set_state(st["pos"][k], st["vel"][k], st["q"][k], st["omega"][k], inertial=False)

        self.steps = 0
        self.fuel = 0.0
        r_g, _ = self._rel_port()
        
        
        ##Resetting the inspector
        if self.inspect:
            self.inspector.reset()
            self.inspector.update(*self._camera(), att.quat_to_matrix(s.q_t))   # what it sees at the start is free
            self.goal_face = None
            self._update_goal_face()
        self.prev_err = self._err()     
        self.prev_spin = float(np.linalg.norm(s.omega_c))
        
        self.prev_dist = self._progress_dist(r_g)                        # for the progress terms

        return self._obs(), {}
    
    
    # ------------------------------------------------------------------ step (stage 1: physics only)
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)   # never trust the agent
        if self.auto_point and self.inspect and not self._inspected():
            a[3:] = self._point_torque()        # inspecting: the controller turns, the agent only translates
        force = a[:3] * self.u_max * self.sim.chaser_mass                # [N], chaser body frame
        torque = a[3:] * self.tau_max                                    # [N m], chaser body frame
        r_prev, _ = self._rel_port()
        self.sim.step(force, torque)
        
        ## inspection after stepping
        was_inspected = self._inspected()
        new_points = 0
        if self.inspect and not self._blurred():
            dwell = max(1, int(np.ceil(self.inspect_dwell / self.dt - 1e-9)))
            new_points = self.inspector.update(*self._camera(), att.quat_to_matrix(self.sim.q_t), dwell=dwell)
        elif self.inspect:
            self.inspector.interrupt()      # turning too fast: the steady look is broken
        inspected = self._inspected()
        prev_goal = self.goal_face
        if self.inspect:
            self._update_goal_face()
        

        self.steps += 1
        self.fuel += np.linalg.norm(a[:3]) * self.u_max * self.dt        # delta-v used [m/s]

        r_g, v_g = self._rel_port()
        dist = np.linalg.norm(r_g)
        
        err = att.attitude_error_angle(att.IDENTITY, self._att_error())  # docking error (dock check uses this)
        err_shaped = self._err()                                         # what the attitude reward works on
        if inspected and not was_inspected:
            self.prev_err = err_shaped      # switched from camera to docking attitude: no reward for the jump
        
        spin = np.linalg.norm(self._omega_rel())
            
        
        
        # ---- outcomes -------------------------------------------------------------------
        # CONTACT: the chaser's port reaches the plane of the target's port face (goal-frame x
        # goes from < 0, in front, to >= 0). Checking the crossing, not a sphere, means a fast
        # chaser cannot jump through the face between two steps (no tunnelling).
        # At contact, it is a dock only if ALL four hold; anything else is hitting the target.
        lateral = np.linalg.norm(r_g[1:])                 # sideways miss between the port centres
        contact = bool(r_prev[0] < 0.0 <= r_g[0])
        hit_body = False
        if self.keep_out:
            # the port face is finite: crossing its plane far to the side is not a contact, and
            # touching the rest of the target's body is always a crash (checked by _hits_body)
            contact = contact and lateral < self.sim.target_half.min()
            hit_body = self._hits_body(r_g)
        closing = v_g[0]                                  # speed along the approach axis
        docked_ok = (lateral < self.dock_pos_tol and closing < self.dock_speed
                     and err < self.dock_att and spin < self.dock_omega)
        success = bool(contact and docked_ok and not hit_body and inspected)
        early_dock = bool(contact and docked_ok and not hit_body and not inspected)
        crash = bool((contact and not docked_ok) or hit_body)
        out_of_bounds = bool(dist > self.max_dist)
        if self.inspect_only:
            crash = bool(contact or hit_body)
            success = bool(inspected and not crash)
            early_dock = False
        
        # ---- reward ---------------------------------------------------------------------
        # ① translation progress (your 3-DoF term): telescopes, so it cannot be farmed
        d_prog = self._progress_dist(r_g)
        if self.goal_face != prev_goal:
            self.prev_dist = d_prog     # new viewing spot (or the port): no reward for the jump in distance
    
        progress = self.w_progress * (self.prev_dist - d_prog) / self.pos_scale
        # ② attitude progress (your pointing term): telescopes too
        att_progress = self.w_att * (self.prev_err - err_shaped)
        spin_now = float(np.linalg.norm(self.sim.omega_c))
        steady = self.w_steady * (self.prev_spin - spin_now) if (self.inspect and not was_inspected) else 0.0
        self.prev_spin = spin_now
        self.prev_dist, self.prev_err = d_prog, err_shaped
        inspect_bonus = self.w_inspect * new_points / self.inspector.n_points if self.inspect else 0.0        

        # ③ fuel and torque costs
        fuel_pen = -self.w_fuel * np.linalg.norm(a[:3])
        torque_pen = -self.w_torque * np.abs(a[3:]).sum()
        # ④ outcome
        if success:
            terminal = self.r_success
        elif crash:
            terminal = -self.r_crash
        elif out_of_bounds:
            terminal = -self.r_oob
        else:
            terminal = 0.0
            
        ## time penalty
        time_pen = -self.w_time
        reward = float(progress + att_progress + fuel_pen + torque_pen + time_pen + inspect_bonus + steady + terminal)
        terminated = success or crash or out_of_bounds or early_dock   # an early dock ends it, no bonus
        truncated = (self.steps >= self.max_steps) and not terminated


        # ---- approach rules (3-DoF rules, measured along the PORT axis = goal -x) --------------
        along = max(-r_g[0], 0.0)                         # distance in front of the port face
        speed = np.linalg.norm(v_g)                       # relative speed, as seen by the target
        # glide slope: allowed speed grows with distance; >= v0, so dividing by it is safe
        glide_limit = self.glide_v0 + self.glide_c * along
        # cone: allowed sideways offset is tan(30 deg) * along. It shrinks to 0 at the face, so floor
        # it at the docking tolerance (being within 10 cm sideways is always fine; that is the dock)
        cone_allow = max(self.tan_cone * along, self.dock_pos_tol)
        glide_viol = max(0.0, speed - glide_limit) / glide_limit     # 0 = obeyed, 1 = twice the limit
        cone_viol = max(0.0, lateral - cone_allow) / cone_allow
        in_zone = (self.rule_zone is None or (r_g[0] < 0.0 and dist < self.rule_zone)) and inspected
        if not in_zone:
            glide_viol = cone_viol = 0.0                  # outside the approach zone: only "don't hit it"
        costs = {"cone": float(cone_viol > 0), "glide": float(glide_viol > 0)}


        t_glide = self.cat_margin * glide_limit
        t_cone = self.cat_margin * cone_allow
        worst = max(max(0.0, speed - t_glide) / t_glide, max(0.0, lateral - t_cone) / t_cone)
        if not in_zone:
            worst = 0.0                                   # outside the approach zone: no CaT
        # inspecting: a speed limit near the target (CaT)
        insp_speed = float(np.linalg.norm(self.sim.vel))
        insp_viol = 0.0
        if (self.inspect_speed_max is not None and self.inspect and not inspected
                and np.linalg.norm(self.sim.pos) < self.inspect_speed_zone):
            t_insp = self.cat_margin * self.inspect_speed_max
            worst = max(worst, max(0.0, insp_speed - t_insp) / t_insp)
            insp_viol = max(0.0, insp_speed - self.inspect_speed_max) / self.inspect_speed_max
        if self.inspect_speed_max is not None:
            costs["inspect_speed"] = float(insp_viol > 0)
        cat_delta = 0.0
        if worst > 0.0 and self.cat_p_max > 0.0:
            cat_delta = self.cat_min_p + (self.cat_p_max - self.cat_min_p)  * min(1.0, worst / self.cat_full_at)   

       
       
        info = {
            "success": success, "crash": crash, "out_of_bounds": out_of_bounds,
            "dist": dist, "lateral": lateral, "closing_speed": closing,
            "err_deg": float(np.degrees(err)), "spin": spin, "fuel": self.fuel,
            "reward_terms": {"progress": progress, "att_progress": att_progress, "fuel": fuel_pen,
                             "torque": torque_pen, "terminal": terminal,
                             "inspect": inspect_bonus, "steady": steady},
                        "speed": speed,
            "costs": costs, 
            "violations": {"cone": cone_viol, "glide": glide_viol, "inspect_speed": insp_viol}, 
            "cat_delta": cat_delta,
            "early_dock": early_dock,
            "coverage": self.inspector.coverage if self.inspect else 1.0,
        }

       
        return self._obs(), reward, terminated, truncated, info