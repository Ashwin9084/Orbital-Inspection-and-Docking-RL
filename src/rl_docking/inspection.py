"""What the chaser's camera has seen of the target: points on the target's surface, and the test
for whether the camera sees each one.

The target is a box (half-sizes `half`, centre at the LVLH origin). Each of its six faces carries an
n x n grid of points at the centres of the grid cells, so 6 n^2 points in all (150 for n = 5).
Face order: +x, -x, +y, -y, +z, -z (face 3, -y, carries the docking port).

The camera sits at the chaser's docking port and looks along the port axis (chaser body +x), so
pointing the camera and pointing the port are the same skill.

A point counts as seen on a step when all of these hold:
    1. range:     r_min <= |p - c| <= r_max                    (close enough to make out detail)
    2. in view:   angle(camera axis, p - c) <= fov / 2         (inside the camera's cone)
    3. facing:    angle(face normal, c - p) <= max_incidence   (the face points at the camera, and
                                                                not at a grazing angle)
where c is the camera position and p the point, both in LVLH. For a convex box, test 3 is also the
whole occlusion test: a face turned towards the camera cannot be hidden by another face of the box.
(The thin solar panels can hide a narrow strip next to them; that is ignored.)

Once seen, a point stays seen for the rest of the episode. Full inspection = every point seen.
"""

from __future__ import annotations

import numpy as np

FACE_NORMALS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
PORT_FACE = 3   # -y


def box_surface_points(half, n: int = 5):
    """Points at the cell centres of an n x n grid on each face of a box with half-sizes `half`.

    Returns (points (6n^2, 3), normals (6n^2, 3), face index (6n^2,)), all in the target body frame.
    """
    half = np.asarray(half, float)
    u = (np.arange(n) + 0.5) / n * 2.0 - 1.0            # cell centres in [-1, 1], e.g. n=5: -0.8 .. 0.8
    a, b = np.meshgrid(u, u, indexing="ij")
    a, b = a.ravel(), b.ravel()                          # n^2 grid coordinates on one face
    pts, nrm, face = [], [], []
    for k, normal in enumerate(FACE_NORMALS):
        axis = int(np.flatnonzero(normal)[0])            # the axis this face is perpendicular to
        others = [i for i in range(3) if i != axis]      # the two axes that run along the face
        p = np.zeros((n * n, 3))
        p[:, axis] = normal[axis] * half[axis]           # on the face itself
        p[:, others[0]] = a * half[others[0]]
        p[:, others[1]] = b * half[others[1]]
        pts.append(p)
        nrm.append(np.repeat(normal[None], n * n, axis=0))
        face.append(np.full(n * n, k))
    return np.concatenate(pts), np.concatenate(nrm), np.concatenate(face)


class Inspector:
    """Keeps track of which surface points the camera has seen during one episode."""

    def __init__(self, half=(1.0, 1.0, 1.0), n: int = 5, r_min: float = 0.5, r_max: float = 15.0,
                 fov_deg: float = 40.0, max_incidence_deg: float = 70.0):
        self.points, self.normals, self.face = box_surface_points(half, n)
        self.n_points = len(self.points)
        self.r_min, self.r_max = r_min, r_max
        self.cos_half_fov = np.cos(np.radians(fov_deg) / 2)
        self.cos_max_inc = np.cos(np.radians(max_incidence_deg))
        self.seen = np.zeros(self.n_points, bool)
        self.watched = np.zeros(self.n_points, int)    # steps each point has been in view without a break

    def reset(self):
        self.seen[:] = False
        self.watched[:] = 0

    def visible(self, cam_pos, cam_axis, R_t=np.eye(3)):
        """Boolean mask of the points the camera sees right now.

        cam_pos:  camera position in LVLH, relative to the target centre [m]
        cam_axis: unit vector the camera looks along, in LVLH
        R_t:      target body -> LVLH rotation (identity for a target in its home orientation)
        """
        p = self.points @ R_t.T                          # points in LVLH   (row-vector form of R_t @ p)
        nrm = self.normals @ R_t.T                       # normals in LVLH
        ray = p - np.asarray(cam_pos, float)             # camera -> point
        dist = np.linalg.norm(ray, axis=1)
        unit = ray / np.maximum(dist, 1e-9)[:, None]
        in_range = (dist >= self.r_min) & (dist <= self.r_max)
        in_view = unit @ np.asarray(cam_axis, float) >= self.cos_half_fov
        facing = -(unit * nrm).sum(axis=1) >= self.cos_max_inc   # normal . (camera - point) / dist
        return in_range & in_view & facing

    def update(self, cam_pos, cam_axis, R_t=np.eye(3), dwell: int = 1) -> int:
        """Mark what the camera sees now as seen; return how many points were seen for the first time.
        With dwell > 1, a point counts as seen only once it has been in view for `dwell` steps in a row."""
        now = self.visible(cam_pos, cam_axis, R_t)
        self.watched = np.where(now, self.watched + 1, 0)
        now = now & (self.watched >= dwell)
        new = now & ~self.seen
        self.seen |= now
        return int(new.sum())

    def interrupt(self):
        """The view was broken (e.g. motion blur): every point's run of steps in view starts again."""
        self.watched[:] = 0

    @property
    def coverage(self) -> float:
        """Fraction of all points seen so far, 0 .. 1."""
        return float(self.seen.mean())

    @property
    def face_coverage(self) -> np.ndarray:
        """Fraction of each face's points seen so far, shape (6,), in FACE_NORMALS order."""
        return np.array([self.seen[self.face == k].mean() for k in range(6)])

    def complete(self, threshold: float = 1.0) -> bool:
        """Has at least `threshold` of the surface been seen? (1.0 = full inspection)"""
        return self.coverage >= threshold - 1e-9

    def next_face(self, cam_pos, R_t=np.eye(3)):
        """The face with the most unseen points (the largest unseen patch), as its outward normal in LVLH.

        Ties go to the face turned most towards the camera, so the arrow does not flip between equal
        faces. Returns None once everything has been seen.
        """
        unseen = np.array([(~self.seen[self.face == k]).sum() for k in range(6)], float)
        if unseen.max() == 0:
            return None
        normals = FACE_NORMALS @ R_t.T
        c = np.asarray(cam_pos, float)
        towards = normals @ (c / max(np.linalg.norm(c), 1e-9))   # cos(angle between face and camera)
        return normals[int(np.argmax(unseen + 0.01 * towards))]
