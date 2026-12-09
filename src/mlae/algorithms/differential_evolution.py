"""DE/rand/1/bin over explicit image perturbations, with bounded queries."""
from __future__ import annotations
import numpy as np
from .projection import project
from mlae.attack import AttackAccess, AttackTask
from mlae.attack.types import positive_integer


class DifferentialEvolution:
    algorithm_id = "differential_evolution"
    access = AttackAccess.SCORE_BASED
    supported_tasks = frozenset(AttackTask)

    def __init__(self, options, rng):
        self.rng = rng
        self._population_size = options.get("population_size", 20)
        self._mutation = options.get("mutation", .5)
        self._crossover = options.get("crossover", .9)
        positive_integer(self._population_size, "population_size", 4)
        if not np.isfinite(self._mutation) or not 0 < self._mutation <= 2:
            raise ValueError("mutation must be in (0, 2]")
        if not np.isfinite(self._crossover) or not 0 <= self._crossover <= 1:
            raise ValueError("crossover must be in [0, 1]")

    def _evaluate(self, problem, population):
        images = problem.sample.image + population.reshape((-1,) + problem.sample.image.shape)
        feedback = problem.oracle.query(images)
        values = problem.objective.components(feedback).sum(1)
        successful = np.flatnonzero(problem.objective.succeeded(feedback))
        return values, successful

    def run(self, problem):
        count = min(self._population_size, problem.remaining_queries)
        population = self.rng.uniform(-problem.config.epsilon, problem.config.epsilon,
                                      size=(count, problem.sample.dimension)).astype(np.float32)
        population[0] = 0
        population = project(population, problem.sample.image, problem.config)
        values, successful = self._evaluate(problem, population)
        if successful.size:
            return population[successful[0]]
        while count >= 4 and problem.remaining_queries:
            batch_size = min(count, problem.remaining_queries)
            trials = []
            for i in range(batch_size):
                others = np.delete(np.arange(count), i)
                a, b, c = self.rng.choice(others, 3, replace=False)
                mutant = population[a] + self._mutation * (population[b] - population[c])
                mask = self.rng.random(problem.sample.dimension) < self._crossover
                mask[self.rng.integers(problem.sample.dimension)] = True
                trials.append(np.where(mask, mutant, population[i]))
            trials = project(np.asarray(trials, dtype=np.float32), problem.sample.image, problem.config)
            trial_values, successful = self._evaluate(problem, trials)
            if successful.size:
                return trials[successful[0]]
            accepted = trial_values <= values[:batch_size]
            indices = np.flatnonzero(accepted)
            population[indices] = trials[indices]
            values[indices] = trial_values[indices]
        return population[np.argmin(values)].copy()
