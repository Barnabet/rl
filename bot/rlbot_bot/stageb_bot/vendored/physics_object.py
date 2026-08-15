"""Minimal pure-numpy PhysicsObject, duck-type compatible with the parts of
rlgym.rocket_league.api.PhysicsObject that the vendored obs code touches:
position / linear_velocity / angular_velocity / rotation_mtx attributes, the
forward/up column properties, and inverted() (used for ball-prediction
mirroring on the orange team). INV_VEC / INV_MTX values are copied verbatim
from rlgym 2.0."""
import numpy as np

INV_VEC = np.array([-1, -1, 1], dtype=np.float32)
INV_MTX = np.array([[-1, -1, -1], [-1, -1, -1], [1, 1, 1]], dtype=np.float32)


class PhysicsObject:
    __slots__ = ("position", "linear_velocity", "angular_velocity", "rotation_mtx")

    def __init__(self, position=None, linear_velocity=None, angular_velocity=None,
                 rotation_mtx=None):
        self.position = position
        self.linear_velocity = linear_velocity
        self.angular_velocity = angular_velocity
        self.rotation_mtx = rotation_mtx

    def inverted(self) -> "PhysicsObject":
        inv = PhysicsObject()
        inv.position = self.position * INV_VEC
        inv.linear_velocity = self.linear_velocity * INV_VEC
        inv.angular_velocity = self.angular_velocity * INV_VEC
        if self.rotation_mtx is not None:
            inv.rotation_mtx = self.rotation_mtx * INV_MTX
        return inv

    @property
    def forward(self) -> np.ndarray:
        return self.rotation_mtx[:, 0]

    @property
    def up(self) -> np.ndarray:
        return self.rotation_mtx[:, 2]
