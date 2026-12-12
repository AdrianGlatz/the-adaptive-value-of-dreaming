import random
import torch
from rl.brain import Brain
from typing import NamedTuple
from collections import deque
from agents.actions import DIRECTIONS


class Experience(NamedTuple):
    state: object
    action: int
    reward: float
    next_state: object
    done: bool


class Organism:
    def __init__(self, position, config, dqn_config, reward_config, sleep_config):
        self.config = config
        self.dqn_config = dqn_config
        self.reward_config = reward_config
        self.sleep_config = sleep_config

        self.x, self.y = position
        self.start_position = position
        self.energy = config.max_energy
        self.alive = True

        self.range = config.perception_radius
        input_size = (
            (2 * config.perception_radius + 1) ** 2
            + 3
            + 1
            + config.memory_length * len(DIRECTIONS)
        )
        self.brain = Brain(dqn_config, input_size)
        self.experience_buffer = deque(maxlen=dqn_config.replay_capacity)
        self.action_history = deque(maxlen=config.memory_length)
        self.sleeping = False
        self.phase_steps = 0

    def move(self, direction, world):
        if not self.alive or self.energy <= 0:
            raise RuntimeError("Cannot move a dead organism")

        dx, dy = DIRECTIONS[direction]
        new_x = self.x + dx
        new_y = self.y + dy

        if 0 <= new_y < world.height and 0 <= new_x < world.width:
            self.x = new_x
            self.y = new_y

            self.energy -= self.config.move_energy

            if (self.x, self.y) in world.foods:
                self.energy = min(
                    self.config.max_energy, self.energy + self.config.food_energy
                )
                world.foods.remove((self.x, self.y))
                reward = self.reward_config.food
            else:
                reward = self.reward_config.move

            if self.energy <= 0:
                self.alive = False
                return self.reward_config.death

            return reward

        else:
            self.energy -= self.config.move_energy
            if self.energy <= 0:
                self.alive = False
                return self.reward_config.death
            return self.reward_config.border

    def random_move(self, world):
        if self.energy <= 0 or not self.alive:
            return

        direction = random.choice(list(DIRECTIONS.keys()))
        self.move(direction, world)

    def perceive(self, world, radius):
        if self.energy <= 0 or not self.alive:
            return None
        situation = world.get_perception(self, radius)
        situation.extend(world.get_predator_perception(self, radius))
        situation.append(self.energy / self.config.max_energy)
        situation.extend(self.encode_action_history())
        return situation

    def thoughtful_move(self, world, radius, epsilon):
        if self.energy <= 0 or not self.alive:
            return None

        situation = self.perceive(world, radius)
        situation_tensor = torch.tensor(situation, dtype=torch.float32)

        action = self.brain.choose_action(situation_tensor, epsilon)
        direction = list(DIRECTIONS.keys())[action]

        reward = self.move(direction, world)
        self.action_history.append(action)

        return situation_tensor, action, reward

    def store_experience(self, state, action, reward, next_state, done):
        experience = Experience(state, action, reward, next_state, done)
        self.experience_buffer.append(experience)

    def reset(self):
        self.x = self.start_position[0]
        self.y = self.start_position[1]

        self.energy = self.config.max_energy
        self.alive = True
        self.action_history.clear()
        self.phase_steps = 0
        self.sleeping = False

    def encode_action_history(self):
        missing_actions = self.config.memory_length - len(self.action_history)
        encoded_history = [0] * (missing_actions * len(DIRECTIONS))

        for action in self.action_history:
            one_hot = [0] * len(DIRECTIONS)
            one_hot[action] = 1
            encoded_history.extend(one_hot)

        return encoded_history

    def learn(self, gamma):
        if len(self.experience_buffer) >= self.dqn_config.batch_size:
            batch = random.sample(
                list(self.experience_buffer), self.dqn_config.batch_size
            )
            self.brain.train_batch(batch, gamma)

    def update_sleep_state(self):
        if not self.sleep_config.enabled:
            return

        self.phase_steps += 1

        if self.sleeping:
            if self.phase_steps >= self.sleep_config.sleep_duration:
                self.sleeping = False
                self.phase_steps = 0
        else:
            if self.phase_steps >= self.sleep_config.wake_duration:
                self.sleeping = True
                self.phase_steps = 0
