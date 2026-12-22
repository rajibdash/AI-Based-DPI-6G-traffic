# Author: Rajib Dash
"""Scaling decision for DPI virtual network functions (VNFs)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class VnfAutoscaler:
    """Scale up at once; scale down only after ``cooldown`` quiet checks.

    It returns a replica count. Applying it (Kubernetes, OpenStack...) is up to
    the orchestrator.
    """

    capacity: float                 # flows/s one replica sustains; measure it with `dpi6g benchmark`
    target_utilisation: float = 0.7
    min_replicas: int = 1
    max_replicas: int = 20
    cooldown: int = 3
    replicas: int = 1
    _quiet: int = 0

    def update(self, offered: float) -> int:
        need = math.ceil(offered / (self.capacity * self.target_utilisation))
        need = min(max(need, self.min_replicas), self.max_replicas)
        if need >= self.replicas:
            self.replicas, self._quiet = need, 0
        else:
            self._quiet += 1
            if self._quiet >= self.cooldown:
                self.replicas, self._quiet = need, 0
        return self.replicas
