"""LRSF: least-restrictive safety filter (Stage 4).

    u = u_nom   if V > threshold      else   u = u_safe(grad V)

Agreed setting (2026-11-28): the value function keeps robot radius 0.25 m, the simulated robot has radius 0.24 m
(1 cm margin), threshold = -0.005 m. mode="always" applies u_safe at every step (used to test u_safe itself).
"""
import numpy as np

from .value_fn import u_safe


class LRSF:
    def __init__(self, threshold=0.005, u_min=(0.0, -1.0), u_max=(1.0, 1.0), mode="switch"):
        self.threshold, self.u_min, self.u_max, self.mode = threshold, u_min, u_max, mode

    def __call__(self, u_nom, V, grad):
        """Returns (u, active)."""
        if self.mode == "always" or V <= self.threshold:
            return u_safe(grad, self.u_min, self.u_max), True
        return np.asarray(u_nom, float), False
