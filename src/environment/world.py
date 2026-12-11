import numpy as np


class World:

    def __init__(self, config, seed=None):
        self.name = "World"
        self.height = config.height
        self.width = config.width
        self.grid = np.zeros((config.height, config.width), dtype=int)
        self.foods = set()
        self.predators = []

        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def generate_food(self, amount):
        placed = 0

        if amount > self.grid.size - len(self.foods):
            raise ValueError("Not enough empty fields")

        while placed < amount:
            x = int(self.rng.integers(0, self.width))
            y = int(self.rng.integers(0, self.height))

            if (x, y) not in self.foods:
                placed += 1
                self.foods.add((x, y))

    def get_perception(self, organism, radius):
        perception = []
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                x = organism.x + dx
                y = organism.y + dy
                if not 0 <= x < self.width or not 0 <= y < self.height:
                    perception.append(-1)
                elif (x, y) in self.foods:
                    perception.append(1)
                else:
                    perception.append(0)
        return perception

    def get_predator_perception(self, organism, radius):
        distance = self.height + self.width
        nearest_predator = None
        nearest_p_dx = 0
        nearest_p_dy = 0

        for predator in self.predators:
            dx = predator.x - organism.x
            dy = predator.y - organism.y

            if abs(dx) <= radius and abs(dy) <= radius:
                if abs(dx) + abs(dy) < distance:
                    distance = abs(dx) + abs(dy)
                    nearest_predator = predator
                    nearest_p_dx = dx
                    nearest_p_dy = dy

        if nearest_predator is None:
            return [0, 0, 0]

        return [1, nearest_p_dx / radius, nearest_p_dy / radius]
