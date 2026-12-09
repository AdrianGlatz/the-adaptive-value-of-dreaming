import random
import numpy as np
import torch

from agents.organism import Organism
from simulation import Simulation
from environment.world import World


class Evaluation:
    def __init__(self, simulation):
        self.simulation = simulation

    def evaluate_episode(self, simulation, max_steps=None):
        if max_steps is None:
            max_steps = simulation.config.evaluation_steps
        if len(simulation.organisms) != 1:
            raise ValueError("Evaluation requires exactly one agent")
        agent = simulation.organisms[0]

        if not agent.alive:
            agent.reset()

        total_reward = 0
        food_count = 0
        steps = 0
        positions = [(agent.x, agent.y)]

        while agent.alive and steps < max_steps:
            reward = simulation.step(training=False, auto_reset=False)[0]

            total_reward += reward
            steps += 1
            positions.append((agent.x, agent.y))

            if reward == simulation.config.reward.food:
                food_count += 1

        unique_position_ratio = self.calculate_unique_position_ratio(positions)
        revisit_ratio = self.calculate_revisit_ratio(positions)

        return {
            "total_reward": total_reward,
            "food_count": food_count,
            "steps": steps,
            "died": not agent.alive,
            "unique_position_ratio": unique_position_ratio,
            "revisit_ratio": revisit_ratio,
        }

    def evaluate_agent(self, simulation, steps=None):
        if steps is None:
            steps = simulation.config.evaluation_steps
        total_reward = 0
        food_count = 0
        death_count = 0
        survival_times = []
        elapsed_steps = 0
        weighted_revisit_sum = 0.0
        weighted_unique_sum = 0.0
        total_positions = 0

        while elapsed_steps < steps:
            episode = self.evaluate_episode(simulation, steps - elapsed_steps)

            total_reward += episode["total_reward"]
            food_count += episode["food_count"]
            elapsed_steps += episode["steps"]
            weighted_revisit_sum += episode["revisit_ratio"] * episode["steps"]
            total_positions += episode["steps"] + 1
            weighted_unique_sum += episode["unique_position_ratio"] * total_positions

            if episode["died"]:
                death_count += 1
                survival_times.append(episode["steps"])

        mean_survival = float(np.mean(survival_times)) if survival_times else None
        revisit_ratio = (
            weighted_revisit_sum / elapsed_steps if elapsed_steps > 0 else 0.0
        )
        unique_position_ratio = (
            weighted_unique_sum / total_positions if total_positions > 0 else 0.0
        )

        return {
            "total_reward": total_reward,
            "food_count": food_count,
            "death_count": death_count,
            "mean_survival": mean_survival,
            "revisit_ratio": revisit_ratio,
            "unique_position_ratio": unique_position_ratio,
        }

    def evaluate_multiple_seeds(self, organism, seeds, steps=None):
        if steps is None:
            steps = self.simulation.config.evaluation_steps
        results = {}

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()

        try:
            for seed in seeds:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)

                world = World(self.simulation.config.world, seed=seed)
                world.generate_food(self.simulation.config.world.initial_food)

                agent = Organism(
                    organism.start_position,
                    self.simulation.config.organism,
                    self.simulation.config.dqn,
                    self.simulation.config.reward,
                    self.simulation.config.sleep,
                )
                agent.brain.load_state_dict(organism.brain.state_dict())
                agent.brain.eval()

                test_simulation = Simulation(world, [agent], self.simulation.config)

                results[seed] = self.evaluate_agent(test_simulation, steps)

            return results

        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)

    @staticmethod
    def calculate_unique_position_ratio(positions):
        length_before = len(positions)
        position_set = set(positions)
        length_after = len(position_set)
        return length_after / length_before if length_before > 0 else 0.0

    @staticmethod
    def calculate_revisit_ratio(positions, window_size=5):
        if len(positions) < 2:
            return 0.0

        revisit_count = 0
        for i in range(1, len(positions)):
            current_window = positions[max(0, i - window_size) : i]
            if positions[i] in current_window:
                revisit_count += 1
        return revisit_count / (len(positions) - 1)
