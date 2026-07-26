from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


class ParticleSwarmOptimizer:
    """
    Binary Particle Swarm Optimizer.

    Particle positions are actual 0/1 antenna-cell decisions.
    Particle velocities are continuous values that are converted
    into probabilities through the sigmoid function.

    The optimizer minimizes the supplied score.
    """

    def __init__(
        self,
        lower_bounds: Optional[Sequence[float]] = None,
        upper_bounds: Optional[Sequence[float]] = None,
        *,
        n_dimensions: Optional[int] = None,
        n_particles: int = 8,
        inertia_start: float = 0.90,
        inertia_end: float = 0.40,
        cognitive: float = 1.50,
        social: float = 1.50,
        velocity_limit: float = 4.0,
        max_generations: int = 10,
        seed: Optional[int] = None,
    ):
        if n_dimensions is None:
            if lower_bounds is None:
                raise ValueError(
                    "Provide n_dimensions or lower_bounds."
                )

            n_dimensions = len(lower_bounds)

        if n_dimensions <= 0:
            raise ValueError(
                "n_dimensions must be positive."
            )

        if n_particles <= 0:
            raise ValueError(
                "n_particles must be positive."
            )

        self.rng = np.random.default_rng(seed)

        self.n_particles = int(n_particles)
        self.dim = int(n_dimensions)

        self.inertia_start = float(inertia_start)
        self.inertia_end = float(inertia_end)
        self.cognitive = float(cognitive)
        self.social = float(social)
        self.velocity_limit = abs(
            float(velocity_limit)
        )

        self.max_generations = max(
            1,
            int(max_generations),
        )

        self.generation = 0

        # Actual binary antenna designs.
        self.positions = self.rng.integers(
            0,
            2,
            size=(self.n_particles, self.dim),
            dtype=np.int8,
        )

        # Binary PSO still uses continuous velocities.
        self.velocities = self.rng.uniform(
            -1.0,
            1.0,
            size=(self.n_particles, self.dim),
        )

        self.personal_best_positions = (
            self.positions.copy()
        )

        self.personal_best_scores = np.full(
            self.n_particles,
            np.inf,
            dtype=float,
        )

        self.global_best_position = (
            self.positions[0].copy()
        )

        self.global_best_score = np.inf

    def ask(self) -> np.ndarray:
        """Return the current binary candidate designs."""

        return self.positions.copy()

    def _current_inertia(self) -> float:
        """
        Decrease inertia over time.

        Early generations explore more.
        Later generations focus around the best designs.
        """

        if self.max_generations <= 1:
            return self.inertia_end

        progress = min(
            self.generation
            / float(self.max_generations - 1),
            1.0,
        )

        return (
            self.inertia_start
            + progress
            * (
                self.inertia_end
                - self.inertia_start
            )
        )

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        values = np.clip(
            values,
            -60.0,
            60.0,
        )

        return 1.0 / (
            1.0 + np.exp(-values)
        )

    def tell(
        self,
        scores: Sequence[float],
    ) -> None:
        """
        Supply one minimization score for every particle,
        then generate the next binary swarm.
        """

        scores_array = np.asarray(
            scores,
            dtype=float,
        )

        expected_shape = (
            self.n_particles,
        )

        if scores_array.shape != expected_shape:
            raise ValueError(
                "Expected one score per particle. "
                f"Expected {expected_shape}, "
                f"got {scores_array.shape}."
            )

        if not np.all(
            np.isfinite(scores_array)
        ):
            raise ValueError(
                "All particle scores must be finite."
            )

        # Update each particle's personal best.
        improved = (
            scores_array
            < self.personal_best_scores
        )

        self.personal_best_scores[
            improved
        ] = scores_array[improved]

        self.personal_best_positions[
            improved
        ] = self.positions[improved].copy()

        # Update the swarm's global best.
        generation_best_index = int(
            np.argmin(scores_array)
        )

        generation_best_score = float(
            scores_array[generation_best_index]
        )

        if (
            generation_best_score
            < self.global_best_score
        ):
            self.global_best_score = (
                generation_best_score
            )

            self.global_best_position = (
                self.positions[
                    generation_best_index
                ].copy()
            )

        r1 = self.rng.random(
            size=self.positions.shape
        )

        r2 = self.rng.random(
            size=self.positions.shape
        )

        inertia = self._current_inertia()

        self.velocities = (
            inertia * self.velocities
            + self.cognitive
            * r1
            * (
                self.personal_best_positions
                - self.positions
            )
            + self.social
            * r2
            * (
                self.global_best_position
                - self.positions
            )
        )

        self.velocities = np.clip(
            self.velocities,
            -self.velocity_limit,
            self.velocity_limit,
        )

        probabilities = self._sigmoid(
            self.velocities
        )

        random_values = self.rng.random(
            size=self.positions.shape
        )

        self.positions = (
            random_values < probabilities
        ).astype(np.int8)

        self.generation += 1

    def best(self):
        """Return the best binary vector and its score."""

        return (
            self.global_best_position.copy(),
            float(self.global_best_score),
        )