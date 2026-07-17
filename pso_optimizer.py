import numpy as np


class ParticleSwarmOptimizer:
    def __init__(
        self,
        lower_bounds,
        upper_bounds,
        n_particles=8,
        inertia=0.7,
        cognitive=1.5,
        social=1.5,
        seed=None,
    ):
        self.rng = np.random.default_rng(seed)

        self.lower_bounds = np.asarray(lower_bounds, dtype=float)
        self.upper_bounds = np.asarray(upper_bounds, dtype=float)

        self.n_particles = n_particles
        self.dim = len(self.lower_bounds)

        self.inertia = inertia
        self.cognitive = cognitive
        self.social = social

        self.positions = self.rng.uniform(
            self.lower_bounds,
            self.upper_bounds,
            size=(n_particles, self.dim),
        )

        self.velocities = self.rng.uniform(
            -0.1,
            0.1,
            size=(n_particles, self.dim),
        )

        self.personal_best_positions = self.positions.copy()
        self.personal_best_scores = np.full(n_particles, np.inf)

        self.global_best_position = self.positions[0].copy()
        self.global_best_score = np.inf

    def ask(self):
        return self.positions.copy()

    def tell(self, scores):
        scores = np.asarray(scores, dtype=float)

        for i, score in enumerate(scores):
            if score < self.personal_best_scores[i]:
                self.personal_best_scores[i] = score
                self.personal_best_positions[i] = self.positions[i].copy()

            if score < self.global_best_score:
                self.global_best_score = score
                self.global_best_position = self.positions[i].copy()

        r1 = self.rng.random(size=self.positions.shape)
        r2 = self.rng.random(size=self.positions.shape)

        self.velocities = (
            self.inertia * self.velocities
            + self.cognitive * r1 * (self.personal_best_positions - self.positions)
            + self.social * r2 * (self.global_best_position - self.positions)
        )

        self.positions = self.positions + self.velocities

        self.positions = np.clip(
            self.positions,
            self.lower_bounds,
            self.upper_bounds,
        )

    def best(self):
        return self.global_best_position.copy(), float(self.global_best_score)