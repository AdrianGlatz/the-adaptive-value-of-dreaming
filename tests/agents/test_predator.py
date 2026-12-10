import pytest

from config import WorldConfig, PredatorConfig, DQNConfig, RewardConfig
from agents.predator import Predator
from environment.world import World

def create_predator(position=(1, 1)):
    return Predator(position, PredatorConfig(detection_range=2, policy="chase"))

def create_world(width=5, height=5, seed=42):
    return World(WorldConfig(width=width, height=height), seed=seed)

class TestPredator:
    def test_move(self):
        predator = create_predator((1, 1))
        world = create_world(width=5, height=5)

        predator.move("down", world)
        assert (predator.x, predator.y) == (1, 2)

    def test_border_collision(self):
        predator = create_predator((0, 0))
        world = create_world(width=3, height=3)

        predator.move("up", world)
        assert (predator.x, predator.y) == (0, 0)

    def test_can_detect(self):
        predator = create_predator((1, 1))
        organism = type("Organism", (), {"x": 2, "y": 2, "alive": True})()

        assert predator.can_detect(organism) is True

        organism.x = 4
        organism.y = 4
        assert predator.can_detect(organism) is False

    def test_chase_policy(self):
        predator = create_predator((1, 1))
        organism = type("Organism", (), {"x": 3, "y": 1, "alive": True})()

        action = predator.choose_action(organism)
        assert action == "right"

        organism.x = 1
        organism.y = 3
        action = predator.choose_action(organism)
        assert action == "down"

    def test_reset(self):
        predator = create_predator((1, 1))
        predator.move("down", create_world())
        assert (predator.x, predator.y) == (1, 2)

        predator.reset()
        assert (predator.x, predator.y) == (1, 1)

