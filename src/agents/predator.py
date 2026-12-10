import random

from agents.actions import DIRECTIONS
from config import PredatorConfig


class Predator:
    def __init__(self, position, config: PredatorConfig):
        self.x, self.y = position
        self.start_position = position
        self.config = config


    def move(self, direction, world):
        dx, dy = DIRECTIONS[direction]
        new_x = self.x + dx
        new_y = self.y + dy

        if 0 <= new_x < world.width and 0 <= new_y < world.height:
            self.x = new_x
            self.y = new_y

    def distance_to(self, organism):
        return (abs(self.x - organism.x) + abs(self.y - organism.y))

    def can_detect(self, organism):
        if organism is None or not organism.alive:
            return False
        distance = self.distance_to(organism)
        return distance <= self.config.detection_range

    def choose_action(self, organism):
        if not self.can_detect(organism):
            return random.choice(list(DIRECTIONS.keys()))

        if self.config.policy == "chase":
            dx = organism.x - self.x
            dy = organism.y - self.y
            if dx == 0 and dy == 0:
                return None
            elif abs(dx) > abs(dy):
                return "right" if dx > 0 else "left"
            else:
                return "down" if dy > 0 else "up"


    def step(self, world, organism):
        action = self.choose_action(organism)
        if action is not None:
            self.move(action, world)

    def reset(self):
        self.x, self.y = self.start_position