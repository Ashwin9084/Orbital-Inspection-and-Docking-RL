"""6-DoF proximity physics in MuJoCo: a free-flying chaser and a rotating target in the LVLH frame.

MuJoCo's world frame is the target's LVLH (Hill) frame, the same axes as cw_dynamics.py:
    x radial (away from Earth), y along-track, z cross-track (orbit normal).
The target's centre of mass sits at the origin (it defines LVLH); it can only rotate (ball joint).
The chaser is a free body (free joint): position, velocity, orientation, angular velocity.

MuJoCo integrates rigid bodies in an inertial world. LVLH is not inertial: it rotates at the mean
motion n about z, once per orbit. Two corrections, added as generalised forces through MuJoCo's
passive-force callback, which MuJoCo calls at every stage of its RK4 integrator (so they are as
accurate as the integrator itself; the controller's force and torque go through the same path):
  translation: the Clohessy-Wiltshire terms (gravity gradient + Coriolis + centrifugal),
               a = [3 n^2 x + 2 n vy, -2 n vx, -n^2 z]   (cw_dynamics.cw_ode)
  rotation:    a body that is not rotating in INERTIAL space appears to turn at -n about z in
               LVLH. The torque below makes MuJoCo's LVLH-relative rotation follow the true
               (inertial) Euler equations. Without it, after one 600 s approach the attitude
               would be off by n * 600 s ~ 40 deg at 400 km.

Accuracy (substeps = 1, i.e. one RK4 step per 1 s control step; tests): translation matches the
exact CW solution to under 1e-6 m after 600 s; a tumbling target matches the inertial Euler
equations to ~2e-6 deg after 600 s, a torqued chaser to ~2e-4 deg after 60 s. Speed ~1800 steps/s.

Conventions (checked in the tests): quaternions are Hamilton, scalar first, body -> LVLH, exactly
as attitude.py and MuJoCo use them. Angular velocities are in the BODY frame:
  omega       relative to LVLH (what MuJoCo stores),
  omega_inert relative to inertial space (what a gyro measures) = omega + R^T [0, 0, n].
Forces and torques commanded by a controller are in the CHASER BODY frame (thrusters and
reaction wheels are fixed to the body).
"""

from __future__ import annotations

import mujoco
import numpy as np

from rl_docking import attitude as att
from rl_docking.cw_dynamics import mean_motion

XML = """
<mujoco model="lvlh_docking">
  <option gravity="0 0 0" timestep="{timestep}" integrator="RK4">
    <flag contact="disable"/>
  </option>
  <!-- visuals only (geoms have no effect on the dynamics: masses come from <inertial>) -->
  <visual>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6" specular="0.1 0.1 0.1"/>
    <quality shadowsize="0"/>
  </visual>
  <asset>
    <texture name="space" type="skybox" builtin="gradient" rgb1="0.06 0.08 0.16" rgb2="0.0 0.0 0.02" width="256" height="256"/>
    <material name="gold" rgba="0.80 0.66 0.30 1" specular="0.4" shininess="0.3"/>
    <material name="panel" rgba="0.12 0.25 0.60 1" specular="0.6" shininess="0.6"/>
    <material name="hull" rgba="0.85 0.86 0.88 1" specular="0.3"/>
    <material name="port" rgba="0.90 0.15 0.12 1"/>
  </asset>
  <worldbody>
    <light pos="10 -30 25" dir="-0.3 0.8 -0.6" diffuse="0.7 0.7 0.7" directional="true"/>
    <body name="target" pos="0 0 0">
      <joint name="target_ball" type="ball" damping="0"/>
      <inertial pos="0 0 0" mass="{target_mass}" diaginertia="{target_I}"/>
      <geom type="box" size="{target_half}" material="gold"/>
      <!-- flat solar panels along target +/-x, away from the port on -y -->
      <geom type="box" pos="{panel_x} 0 0" size="1.6 0.6 0.02" material="panel"/>
      <geom type="box" pos="-{panel_x} 0 0" size="1.6 0.6 0.02" material="panel"/>
      <!-- docking ring on the -y face -->
      <geom type="cylinder" pos="{target_port}" zaxis="0 1 0" size="0.25 0.03" material="port"/>
      <site name="target_port" pos="{target_port}" size="0.08" rgba="0.9 0.1 0.1 1"/>
    </body>
    <body name="chaser" pos="0 -20 0">
      <freejoint name="chaser_free"/>
      <inertial pos="0 0 0" mass="{chaser_mass}" diaginertia="{chaser_I}"/>
      <geom type="box" size="{chaser_half}" material="hull"/>
      <!-- small solar wings along body +/-y and the docking probe on the +x face -->
      <geom type="box" pos="0 {wing_y} 0" size="0.3 0.45 0.01" material="panel"/>
      <geom type="box" pos="0 -{wing_y} 0" size="0.3 0.45 0.01" material="panel"/>
      <geom type="cylinder" pos="{chaser_port}" zaxis="1 0 0" size="0.15 0.03" material="port"/>
      <site name="chaser_port" pos="{chaser_port}" size="0.06" rgba="0.9 0.1 0.1 1"/>
    </body>
    <!-- the docked pose of the chaser, drawn as a translucent ghost (mocap: no dynamics) -->
    <body name="ghost" mocap="true" pos="0 -20 0">
      <geom type="box" size="{chaser_half}" rgba="0.9 0.9 0.9 0.18" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 {wing_y} 0" size="0.3 0.45 0.01" rgba="0.5 0.6 0.9 0.18" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -{wing_y} 0" size="0.3 0.45 0.01" rgba="0.5 0.6 0.9 0.18" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


class LVLHDocking:
    """Chaser + target in LVLH, stepped by MuJoCo with CW and frame-rotation corrections.

    Ports: the chaser's docking port is on its +x face, pointing along body +x; the target's port
    is on its -y face, pointing along target -y (towards a chaser coming from behind, -y in
    LVLH, when the target is in its home orientation). Docked = ports touching, port axes
    opposite, roll aligned.
    """

    def __init__(self, altitude_m: float = 400e3, dt: float = 1.0, substeps: int = 1,
                 chaser_mass: float = 100.0, chaser_I=(10.0, 12.0, 15.0), chaser_half=(0.5, 0.4, 0.4),
                 target_mass: float = 1000.0, target_I=(300.0, 400.0, 500.0), target_half=(1.0, 1.0, 1.0)):
        self.n = mean_motion(altitude_m)
        self.dt, self.substeps = float(dt), int(substeps)
        self.chaser_I = np.asarray(chaser_I, float)
        self.target_I = np.asarray(target_I, float)
        self.chaser_mass = float(chaser_mass)
        self.chaser_half = np.asarray(chaser_half, float)   # box half-sizes [m], for collision checks
        self.target_half = np.asarray(target_half, float)
        f = lambda v: " ".join(f"{x:g}" for x in v)
        self.chaser_port_body = np.array([chaser_half[0], 0.0, 0.0])      # +x face
        self.target_port_body = np.array([0.0, -target_half[1], 0.0])     # -y face
        self.chaser_port_axis = np.array([1.0, 0.0, 0.0])
        self.target_port_axis = np.array([0.0, -1.0, 0.0])
        xml = XML.format(timestep=self.dt / self.substeps, target_mass=target_mass, target_I=f(target_I),
                         target_half=f(target_half), panel_x=target_half[0] + 1.6,
                         target_port=f(self.target_port_body),
                         chaser_mass=chaser_mass, chaser_I=f(chaser_I), chaser_half=f(chaser_half),
                         chaser_port=f(self.chaser_port_body), wing_y=chaser_half[1] + 0.45)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.c_body = self.model.body("chaser").id
        self.t_body = self.model.body("target").id
        jc, jt = self.model.joint("chaser_free"), self.model.joint("target_ball")
        self.c_qpos, self.c_qvel = jc.qposadr[0], jc.dofadr[0]     # pos(3) quat(4) / vel(3) omega(3)
        self.t_qpos, self.t_qvel = jt.qposadr[0], jt.dofadr[0]     # quat(4) / omega(3)
        self.Omega = np.array([0.0, 0.0, self.n])                  # LVLH rotation, inertial rate, LVLH axes
        self.force_body = np.zeros(3)
        self.torque_body = np.zeros(3)

    # ------------------------------------------------------------------ state access
    def set_state(self, pos, vel, q_c, omega_c, q_t=att.IDENTITY, omega_t=np.zeros(3), inertial=True):
        """Set the full state. Angular velocities in body frames; inertial=True means they are
        relative to inertial space (gyro), False means relative to LVLH."""
        d = self.data
        q_c, q_t = att.quat_normalize(np.asarray(q_c, float)), att.quat_normalize(np.asarray(q_t, float))
        d.qpos[self.c_qpos:self.c_qpos + 3] = pos
        d.qpos[self.c_qpos + 3:self.c_qpos + 7] = q_c
        d.qvel[self.c_qvel:self.c_qvel + 3] = vel
        d.qpos[self.t_qpos:self.t_qpos + 4] = q_t
        oc, ot = np.asarray(omega_c, float), np.asarray(omega_t, float)
        if inertial:
            oc = oc - att.quat_to_matrix(q_c).T @ self.Omega
            ot = ot - att.quat_to_matrix(q_t).T @ self.Omega
        d.qvel[self.c_qvel + 3:self.c_qvel + 6] = oc
        d.qvel[self.t_qvel:self.t_qvel + 3] = ot
        d.time = 0.0
        mujoco.mj_forward(self.model, self.data)

    @property
    def pos(self):
        return self.data.qpos[self.c_qpos:self.c_qpos + 3].copy()

    @property
    def vel(self):
        return self.data.qvel[self.c_qvel:self.c_qvel + 3].copy()

    @property
    def q_c(self):
        return self.data.qpos[self.c_qpos + 3:self.c_qpos + 7].copy()

    @property
    def omega_c(self):
        """Chaser angular velocity relative to LVLH, chaser body frame."""
        return self.data.qvel[self.c_qvel + 3:self.c_qvel + 6].copy()

    @property
    def q_t(self):
        return self.data.qpos[self.t_qpos:self.t_qpos + 4].copy()

    @property
    def omega_t(self):
        """Target angular velocity relative to LVLH, target body frame."""
        return self.data.qvel[self.t_qvel:self.t_qvel + 3].copy()

    def omega_inertial(self, q, omega):
        return omega + att.quat_to_matrix(q).T @ self.Omega

    @property
    def omega_c_inertial(self):
        return self.omega_inertial(self.q_c, self.omega_c)

    @property
    def omega_t_inertial(self):
        return self.omega_inertial(self.q_t, self.omega_t)

    def ports(self):
        """World (LVLH) positions and pointing axes of both ports."""
        Rc, Rt = att.quat_to_matrix(self.q_c), att.quat_to_matrix(self.q_t)
        return (self.pos + Rc @ self.chaser_port_body, Rc @ self.chaser_port_axis,
                Rt @ self.target_port_body, Rt @ self.target_port_axis)

    # ------------------------------------------------------------------ dynamics
    @staticmethod
    def _rotating_frame_torque(R, omega, I, Omega):
        """Body-frame torque making MuJoCo's LVLH-relative rotation obey the inertial Euler equations.

        MuJoCo computes  I w'_mj = tau - w x I w           (w = LVLH-relative)
        True dynamics:   I W'    = tau - W x I W           (W = w + b, inertial; b = R^T Omega)
        and w' = W' + w x b   (Omega is constant in LVLH).
        Expanding W x I W, the w x I w terms cancel and only terms proportional to n remain:
            tau_extra = -(w x I b) - (b x I w) - (b x I b) + I (w x b)
        """
        b = R.T @ Omega
        Iw, Ib = I * omega, I * b
        return -np.cross(omega, Ib) - np.cross(b, Iw) - np.cross(b, Ib) + I * np.cross(omega, b)

    def _add_forces(self, d):
        """Called by MuJoCo at every RK4 stage, with that stage's state in d (positions, velocities
        and the body rotation matrices d.xmat are already computed for that stage).

        Generalised forces: the free joint's linear dofs are in the WORLD (LVLH) frame, its angular
        dofs and the ball joint's dofs in the BODY frame, so body-frame thrust is rotated into LVLH
        and body-frame torques are added as they are."""
        cv, tv, n = self.c_qvel, self.t_qvel, self.n
        x, _, z = d.qpos[self.c_qpos:self.c_qpos + 3]
        vx, vy, _ = d.qvel[cv:cv + 3]
        Rc = d.xmat[self.c_body].reshape(3, 3)
        Rt = d.xmat[self.t_body].reshape(3, 3)
        a_cw = np.array([3 * n * n * x + 2 * n * vy, -2 * n * vx, -n * n * z])
        d.qfrc_passive[cv:cv + 3] += self.chaser_mass * a_cw + Rc @ self.force_body
        d.qfrc_passive[cv + 3:cv + 6] += self.torque_body + self._rotating_frame_torque(
            Rc, d.qvel[cv + 3:cv + 6], self.chaser_I, self.Omega)
        d.qfrc_passive[tv:tv + 3] += self._rotating_frame_torque(Rt, d.qvel[tv:tv + 3], self.target_I, self.Omega)

    def step(self, force_body=(0.0, 0.0, 0.0), torque_body=(0.0, 0.0, 0.0)):
        """Advance by dt. force_body [N] and torque_body [N m] in the chaser frame, held over dt
        (the thrusters and wheels turn with the body). CW and frame-rotation terms are evaluated
        at every RK4 stage by the callback."""
        self.force_body = np.asarray(force_body, float)
        self.torque_body = np.asarray(torque_body, float)
        # MuJoCo has one global passive-force callback: install ours only while this sim steps
        # (it must not be active while a model compiles, or for other MuJoCo envs)
        mujoco.set_mjcb_passive(lambda m, d: self._add_forces(d))
        try:
            mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        finally:
            mujoco.set_mjcb_passive(None)
