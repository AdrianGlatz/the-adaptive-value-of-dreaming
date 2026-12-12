import random
import torch

from agents.predator import Predator
from config import ExperimentConfig
from environment.world import World
from agents.organism import Organism


class Simulation:
    def __init__(self, world, organisms, config, predator=None):
        self.world = world
        self.organisms = organisms
        self.config = config
        self.steps = 0
        self.predators = [predator] if predator is not None else []
        self.world.predators = self.predators

    def step(self, training=True, auto_reset=True):
        if training:
            dqn = self.config.dqn

            epsilon = max(
                dqn.epsilon_end,
                dqn.epsilon_start
                - (dqn.epsilon_start - dqn.epsilon_end)
                * self.steps
                / dqn.epsilon_decay_steps,
            )
        else:
            epsilon = 0.0

        rewards = []
        pending_experiences = {}

        for i, organism in enumerate(self.organisms):
            if not organism.alive:
                if auto_reset:
                    organism.reset()
                    for predator in self.predators:
                        predator.reset()
                else:
                    rewards.append(None)
                    continue

            if organism.sleeping:
                reward = 0.0
            else:
                state, action, reward = organism.thoughtful_move(
                    self.world, organism.range, epsilon
                )

                pending_experiences[i] = (state, action)

            if organism.alive and self.check_collision(organism):
                organism.alive = False
                reward = self.config.reward.predator_death

            rewards.append(reward)

        predator_config = self.config.predator
        if predator_config is not None and predator_config.enabled:
            if predator_config.move_interval <= 0:
                raise ValueError("Predator move interval must be greater than 0.")

            if (self.steps + 1) % predator_config.move_interval == 0:
                for predator in self.predators:
                    target = min(
                        (o for o in self.organisms if o.alive),
                        key=predator.distance_to,
                        default=None,
                    )
                    predator.step(self.world, target)

            for i, organism in enumerate(self.organisms):
                if organism.alive and self.check_collision(organism):
                    organism.alive = False
                    rewards[i] = self.config.reward.predator_death

        if len(self.world.foods) <= self.config.world.food_threshold:
            self.world.generate_food(self.config.world.food_refill)

        for i, organism in enumerate(self.organisms):
            if rewards[i] is None:
                continue

            if training:
                if i in pending_experiences:
                    state, action = pending_experiences[i]
                    done = not organism.alive

                    if done:
                        next_state = torch.zeros_like(state)
                    else:
                        next_state = torch.tensor(
                            organism.perceive(self.world, organism.range),
                            dtype=torch.float32,
                        )

                    organism.store_experience(
                        state, action, rewards[i], next_state, done
                    )

                if organism.alive or i in pending_experiences:
                    organism.learn(self.config.dqn.gamma)

            if organism.alive:
                organism.update_sleep_state()

        self.steps += 1
        return rewards

    def check_collision(self, organism):
        if self.config.predator is not None and self.config.predator.enabled:
            for predator in self.predators:
                if predator.x == organism.x and predator.y == organism.y:
                    return True
        return False


def create_simulation(config: ExperimentConfig):
    random.seed(config.seed)
    torch.manual_seed(config.seed)

    world = World(config.world, seed=config.seed)
    world.generate_food(config.world.initial_food)

    position = (world.width // 2, world.height // 2)

    predator = None

    if config.predator is not None and config.predator.enabled:
        predator = Predator((0, 0), config.predator)

    organism = Organism(
        position, config.organism, config.dqn, config.reward, config.sleep
    )

    return Simulation(world, [organism], config, predator=predator)
