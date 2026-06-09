"""
APF-based Guide Policy for JSRL (Gou 2025, Section IV-A).

Guide policy drives pursuers toward uniform encirclement at distance dc
using Artificial Potential Field (APF) forces:
  - f_r^{ij}: inter-pursuer repulsion (eq. 7)
  - f_a^{iT}: attraction toward dc-ring (eq. 9)
  - Damping: -kb * vi  (eq. 10)

No obstacles in our AUV environment, so f_o is omitted.

Output: actions (N, 2) in [-1, 1], i.e. normalized force directions.
"""

from __future__ import annotations
import itertools
import math
import numpy as np


def jsrl_guide_ratio(progress: float, rho0: float = 0.8, ks: float = 2.0) -> float:
    """S-shaped JSRL regulator (Gou 2025, eq. 11).

    progress: training progress in JSRL phase, in [0, 1].
    rho0:     initial guide proportion.
    ks:       S-curve steepness (ks=2.0 recommended).
    Returns:  current ratio of guide steps in [0, rho0].
    """
    if progress >= 1.0:
        return 0.0
    x = max(0.0, min(1.0, progress))
    X = 2.0 * x - 1.0
    eps = 1.0 + math.tanh(-ks)
    f = 0.5 * (-math.tanh(ks * X) - eps * X ** 3 + 1.0)
    return rho0 * max(0.0, f)


class APFGuidePolicy:
    """APF guide policy for N pursuers chasing 1 evader in 2D (no obstacles).

    Actions are normalized APF force directions, in [-1, 1]^2.
    """

    def __init__(
        self,
        n_pursuers: int,
        dc: float,
        subgoal_range: float,
        kr: float = 4.5,
        ka: float = 2.0,
        kb: float = 1.5,
    ):
        self.N = n_pursuers
        self.dc = dc
        self.subgoal_range = subgoal_range
        self.kr = kr
        self.ka = ka
        self.kb = kb
        # Ideal inter-pursuer distance on the encirclement ring
        # L = 2 * dc * sin(pi/N)  (chord length for equally spaced N points)
        self.L = 2.0 * dc * math.sin(math.pi / n_pursuers)

    def get_actions(
        self,
        positions: np.ndarray,    # (N, 2)
        evader_pos: np.ndarray,   # (2,)
        velocities: np.ndarray,   # (N, 2)
    ) -> np.ndarray:
        """Returns guide actions (N, 2) in [-1, 1]."""
        N = self.N
        forces = np.zeros((N, 2), dtype=np.float64)

        for i in range(N):
            pi = positions[i]
            vi = velocities[i]

            # --- Attraction toward dc-ring around evader (eq. 9) ---
            diff_T = evader_pos - pi
            d_iT = np.linalg.norm(diff_T)
            if d_iT > 1e-6:
                f_a = self.ka * (d_iT - self.dc) / d_iT * diff_T
            else:
                f_a = np.zeros(2)

            # --- Inter-pursuer repulsion (eq. 7) ---
            f_r = np.zeros(2)
            for j in range(N):
                if j == i:
                    continue
                diff_ij = pi - positions[j]
                d_ij = np.linalg.norm(diff_ij)
                if 1e-6 < d_ij < self.L:
                    f_r += self.kr * (self.L - d_ij) / d_ij * diff_ij

            # --- Total force with velocity damping (eq. 10) ---
            forces[i] = f_r + f_a - self.kb * vi

        # Convert forces to unit-direction actions in [-1, 1]
        actions = np.zeros((N, 2), dtype=np.float32)
        for i in range(N):
            norm = np.linalg.norm(forces[i])
            if norm > 1e-6:
                actions[i] = (forces[i] / norm).astype(np.float32)
            # else: stay zero (no clear gradient)

        return actions


class RingAssignmentGuidePolicy:
    """Guide policy that assigns pursuers to evenly spaced slots on the capture ring.

    The environment's success condition is not just getting close to the evader; all
    pursuers must be near the dc ring and angularly well spaced. This guide makes
    that structure explicit by choosing a ring rotation and one-to-one assignment
    that minimize total distance from pursuers to target slots.
    """

    def __init__(
        self,
        n_pursuers: int,
        dc: float,
        subgoal_range: float,
        n_offsets: int = 24,
        damping: float = 0.35,
        spread_gain: float = 0.2,
    ):
        self.N = int(n_pursuers)
        self.dc = float(dc)
        self.subgoal_range = float(subgoal_range)
        self.n_offsets = max(1, int(n_offsets))
        self.damping = float(damping)
        self.spread_gain = float(spread_gain)
        self._perms = list(itertools.permutations(range(self.N)))

    def _best_slots(self, positions: np.ndarray, evader_pos: np.ndarray) -> np.ndarray:
        best_cost = float("inf")
        best_slots = None
        base = np.arange(self.N, dtype=np.float64) * (2.0 * math.pi / self.N)
        offsets = np.linspace(0.0, 2.0 * math.pi / self.N, self.n_offsets, endpoint=False)

        for offset in offsets:
            angles = base + offset
            slots = evader_pos[None, :] + self.dc * np.stack(
                [np.cos(angles), np.sin(angles)], axis=1
            )
            # N is small in this project, so brute force assignment is robust and dependency-free.
            d2 = ((positions[:, None, :] - slots[None, :, :]) ** 2).sum(axis=2)
            for perm in self._perms:
                cost = float(sum(d2[i, perm[i]] for i in range(self.N)))
                if cost < best_cost:
                    best_cost = cost
                    best_slots = slots[list(perm)]
        return best_slots

    def get_actions(
        self,
        positions: np.ndarray,
        evader_pos: np.ndarray,
        velocities: np.ndarray,
    ) -> np.ndarray:
        positions = np.asarray(positions, dtype=np.float64).reshape(self.N, 2)
        evader_pos = np.asarray(evader_pos, dtype=np.float64).reshape(2)
        velocities = np.asarray(velocities, dtype=np.float64).reshape(self.N, 2)

        slots = self._best_slots(positions, evader_pos)
        actions = np.zeros((self.N, 2), dtype=np.float32)
        for i in range(self.N):
            command = slots[i] - positions[i]

            # A small local spread term prevents two pursuers from shadowing each other
            # while the global slot assignment catches up after evader motion.
            spread = np.zeros(2, dtype=np.float64)
            for j in range(self.N):
                if i == j:
                    continue
                diff = positions[i] - positions[j]
                dist = np.linalg.norm(diff)
                if 1e-6 < dist < self.dc:
                    spread += diff / (dist * dist)

            command = command + self.spread_gain * spread - self.damping * velocities[i]
            norm = np.linalg.norm(command)
            if norm > 1e-6:
                # The high-level action is a normalized subgoal offset. We keep the
                # magnitude saturated for far slots and reduce it near the slot.
                scale = min(1.0, norm / max(self.subgoal_range, 1e-6))
                actions[i] = (scale * command / norm).astype(np.float32)
        return actions


class TerrainPredictiveRingGuidePolicy(RingAssignmentGuidePolicy):
    """Terrain-aware and prediction-aware ring assignment guide.

    This guide is a lightweight implementation of the proposal's "terrain-aware
    target prediction + cooperative encirclement" idea. It keeps the same high
    level action interface as RingAssignmentGuidePolicy, but chooses ring slots
    around a short-horizon predicted target position and scores candidate slots
    by assignment distance, obstacle clearance, direct path blockage, and a
    small terrain-bottleneck bonus.
    """

    def __init__(
        self,
        n_pursuers: int,
        dc: float,
        subgoal_range: float,
        obstacles=None,
        world_size: float = 30.0,
        n_offsets: int = 36,
        damping: float = 0.35,
        spread_gain: float = 0.2,
        prediction_horizon: float = 2.0,
        prediction_blend: float = 0.65,
        clearance_margin: float = 0.75,
        path_block_cost: float = 12.0,
        clearance_cost: float = 3.0,
        bottleneck_bonus: float = 0.35,
        prediction_cost_margin: float = 2.0,
    ):
        super().__init__(
            n_pursuers=n_pursuers,
            dc=dc,
            subgoal_range=subgoal_range,
            n_offsets=n_offsets,
            damping=damping,
            spread_gain=spread_gain,
        )
        self.obstacles = list(obstacles or [])
        self.world_size = float(world_size)
        self.half = self.world_size / 2.0
        self.prediction_horizon = float(prediction_horizon)
        self.prediction_blend = float(np.clip(prediction_blend, 0.0, 1.0))
        self.clearance_margin = float(clearance_margin)
        self.path_block_cost = float(path_block_cost)
        self.clearance_cost = float(clearance_cost)
        self.bottleneck_bonus = float(bottleneck_bonus)
        self.prediction_cost_margin = float(prediction_cost_margin)
        self.last_predicted_center = None
        self.last_slots = None

    def _inside_world(self, p: np.ndarray, margin: float = 0.5) -> bool:
        return (
            -self.half + margin <= float(p[0]) <= self.half - margin
            and -self.half + margin <= float(p[1]) <= self.half - margin
        )

    def _obstacle_dist(self, p: np.ndarray, obs) -> float:
        if hasattr(obs, "dist"):
            return float(obs.dist(p))
        cx, cy, w, h = obs["cx"], obs["cy"], obs["w"], obs["h"]
        dx = max(abs(float(p[0]) - cx) - w / 2.0, 0.0)
        dy = max(abs(float(p[1]) - cy) - h / 2.0, 0.0)
        return math.sqrt(dx * dx + dy * dy)

    def _contains_obstacle(self, p: np.ndarray) -> bool:
        for obs in self.obstacles:
            if hasattr(obs, "contains") and obs.contains(p):
                return True
            if not hasattr(obs, "contains"):
                if abs(float(p[0]) - obs["cx"]) <= obs["w"] / 2.0 and abs(float(p[1]) - obs["cy"]) <= obs["h"] / 2.0:
                    return True
        return False

    def _line_intersects_obstacle(self, p1: np.ndarray, p2: np.ndarray) -> bool:
        for obs in self.obstacles:
            if hasattr(obs, "line_intersects"):
                hit, t, _edge = obs.line_intersects(p1, p2)
                if hit and 0.02 < float(t) < 0.98:
                    return True
        return False

    def _slot_clearance_penalty(self, slot: np.ndarray) -> float:
        if not self._inside_world(slot):
            return 25.0
        if self._contains_obstacle(slot):
            return 25.0
        penalty = 0.0
        for obs in self.obstacles:
            d = self._obstacle_dist(slot, obs)
            if d < self.clearance_margin:
                penalty += (self.clearance_margin - d) ** 2
        return self.clearance_cost * penalty

    def _ray_free_dist(self, origin: np.ndarray, direction: np.ndarray, max_range: float = 8.0) -> float:
        direction = np.asarray(direction, dtype=np.float64)
        norm = np.linalg.norm(direction)
        if norm < 1e-9:
            return max_range
        direction = direction / norm
        end = origin + direction * max_range
        best = max_range
        for obs in self.obstacles:
            if hasattr(obs, "line_intersects"):
                hit, t, _edge = obs.line_intersects(origin, end)
                if hit and 0.0 <= float(t) <= 1.0:
                    best = min(best, max_range * float(t))
        for axis in (0, 1):
            d_comp = direction[axis]
            if abs(d_comp) < 1e-9:
                continue
            for wall in (-self.half, self.half):
                t_wall = (wall - origin[axis]) / d_comp
                if 0.0 <= t_wall <= best:
                    other = 1 - axis
                    cross = origin[other] + direction[other] * t_wall
                    if -self.half <= cross <= self.half:
                        best = min(best, t_wall)
        return float(max(0.0, best))

    def _predict_center(self, evader_pos: np.ndarray, evader_vel: np.ndarray | None) -> np.ndarray:
        evader_pos = np.asarray(evader_pos, dtype=np.float64).reshape(2)
        if evader_vel is None:
            return evader_pos.copy()
        evader_vel = np.asarray(evader_vel, dtype=np.float64).reshape(2)
        raw_pred = evader_pos + evader_vel * self.prediction_horizon
        raw_pred = np.clip(raw_pred, -self.half + 0.8, self.half - 0.8)
        pred = (1.0 - self.prediction_blend) * evader_pos + self.prediction_blend * raw_pred
        if self._contains_obstacle(pred) or not self._inside_world(pred, margin=0.8):
            # Back off along the prediction segment until the center is feasible.
            for alpha in np.linspace(self.prediction_blend, 0.0, 12):
                candidate = (1.0 - alpha) * evader_pos + alpha * raw_pred
                if self._inside_world(candidate, margin=0.8) and not self._contains_obstacle(candidate):
                    return candidate
            return evader_pos.copy()
        return pred

    def _best_slots(
        self,
        positions: np.ndarray,
        evader_pos: np.ndarray,
        evader_vel: np.ndarray | None = None,
    ) -> np.ndarray:
        center = self._predict_center(evader_pos, evader_vel)
        best_cost = float("inf")
        best_slots = None
        base = np.arange(self.N, dtype=np.float64) * (2.0 * math.pi / self.N)
        offsets = np.linspace(0.0, 2.0 * math.pi / self.N, self.n_offsets, endpoint=False)

        for offset in offsets:
            angles = base + offset
            slots = center[None, :] + self.dc * np.stack(
                [np.cos(angles), np.sin(angles)], axis=1
            )
            d = np.linalg.norm(positions[:, None, :] - slots[None, :, :], axis=2)
            slot_penalty = np.array([self._slot_clearance_penalty(s) for s in slots], dtype=np.float64)
            terrain_bonus = np.zeros(self.N, dtype=np.float64)
            for j, slot in enumerate(slots):
                radial = slot - center
                free = self._ray_free_dist(center, radial, max_range=8.0)
                terrain_bonus[j] = self.bottleneck_bonus * (8.0 - free) / 8.0
            for perm in self._perms:
                cost = 0.0
                for i in range(self.N):
                    j = perm[i]
                    cost += d[i, j] + slot_penalty[j] - terrain_bonus[j]
                    if self._line_intersects_obstacle(positions[i], slots[j]):
                        cost += self.path_block_cost
                if cost < best_cost:
                    best_cost = float(cost)
                    best_slots = slots[list(perm)]

        # If the predicted ring is much less feasible than the current ring,
        # fall back to a terrain-scored current-center assignment. This makes
        # the predictor conservative instead of forcing pursuers toward a bad
        # forecast behind obstacles or across long blocked paths.
        current_slots = super()._best_slots(positions, evader_pos)
        current_cost = self._assigned_slots_cost(positions, current_slots, evader_pos)
        if current_cost + self.prediction_cost_margin < best_cost:
            best_slots = current_slots
        self.last_predicted_center = center.copy()
        self.last_slots = best_slots.copy()
        return best_slots

    def _assigned_slots_cost(self, positions: np.ndarray, slots: np.ndarray, center: np.ndarray) -> float:
        cost = 0.0
        for i in range(self.N):
            slot = slots[i]
            cost += float(np.linalg.norm(positions[i] - slot))
            cost += self._slot_clearance_penalty(slot)
            if self._line_intersects_obstacle(positions[i], slot):
                cost += self.path_block_cost
            radial = slot - center
            free = self._ray_free_dist(center, radial, max_range=8.0)
            cost -= self.bottleneck_bonus * (8.0 - free) / 8.0
        return float(cost)

    def get_actions(
        self,
        positions: np.ndarray,
        evader_pos: np.ndarray,
        velocities: np.ndarray,
        evader_vel: np.ndarray | None = None,
    ) -> np.ndarray:
        positions = np.asarray(positions, dtype=np.float64).reshape(self.N, 2)
        evader_pos = np.asarray(evader_pos, dtype=np.float64).reshape(2)
        velocities = np.asarray(velocities, dtype=np.float64).reshape(self.N, 2)

        slots = self._best_slots(positions, evader_pos, evader_vel=evader_vel)
        actions = np.zeros((self.N, 2), dtype=np.float32)
        for i in range(self.N):
            command = slots[i] - positions[i]
            spread = np.zeros(2, dtype=np.float64)
            for j in range(self.N):
                if i == j:
                    continue
                diff = positions[i] - positions[j]
                dist = np.linalg.norm(diff)
                if 1e-6 < dist < self.dc:
                    spread += diff / (dist * dist)
            command = command + self.spread_gain * spread - self.damping * velocities[i]
            norm = np.linalg.norm(command)
            if norm > 1e-6:
                scale = min(1.0, norm / max(self.subgoal_range, 1e-6))
                actions[i] = (scale * command / norm).astype(np.float32)
        return actions
