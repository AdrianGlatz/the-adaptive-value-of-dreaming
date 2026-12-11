import pytest

from config import WorldConfig, OrganismConfig, DQNConfig, RewardConfig, SleepConfig
from agents.organism import Organism
from agents.actions import DIRECTIONS
from environment.world import World


def create_organism(position=(2, 2)):
    return Organism(
        position,
        OrganismConfig(perception_radius=2, memory_length=4),
        DQNConfig(),
        RewardConfig(),
        SleepConfig(enabled=False),
    )


def create_world(width=5, height=5, seed=42):
    return World(WorldConfig(width=width, height=height), seed=seed)


class TestOrganism:

    def test_initialization(self):
        organism = create_organism((2, 3))

        assert organism.x == 2
        assert organism.y == 3
        assert organism.energy == OrganismConfig().max_energy
        assert organism.alive is True

    def test_move(self):
        organism = create_organism()
        world = create_world()

        organism.move("down", world)
        assert organism.y == 3

        organism.move("right", world)
        assert organism.x == 3

        assert organism.energy == (
            OrganismConfig().max_energy - 2 * OrganismConfig().move_energy
        )

        assert organism.move("down", world) == RewardConfig().move

    def test_border_collision(self):
        organism = create_organism((0, 0))
        world = create_world(width=3, height=3)

        reward = organism.move("up", world)

        assert reward == RewardConfig().border
        assert (organism.x, organism.y) == (0, 0)
        assert organism.energy == 99

    def test_eat_food(self):
        organism = create_organism()
        world = create_world()

        organism.energy = 50
        world.foods.add((2, 1))

        reward = organism.move("up", world)

        assert reward == RewardConfig().food
        assert organism.energy == 59
        assert (2, 1) not in world.foods

    def test_death(self):
        organism = create_organism()
        world = create_world()

        organism.energy = 1

        assert organism.move("down", world) == RewardConfig().death
        assert organism.alive is False

        with pytest.raises(RuntimeError):
            organism.move("right", world)

    def test_reset(self):
        organism = create_organism()
        world = create_world()

        organism.energy = 1
        organism.move("up", world)
        organism.reset()

        assert organism.energy == OrganismConfig().max_energy
        assert organism.alive is True
        assert (organism.x, organism.y) == organism.start_position

    def test_max_energy(self):
        organism = create_organism()
        world = create_world()

        world.foods.add((2, 1))
        reward = organism.move("up", world)

        assert reward == RewardConfig().food
        assert organism.energy == OrganismConfig().max_energy

    def test_perception(self):
        organism = create_organism()
        world = create_world()

        organism.energy = 50
        world.foods.add((3, 2))

        radius = organism.config.perception_radius
        perception = organism.perceive(world, radius=radius)

        expected_size = (
            (2 * organism.config.perception_radius + 1) ** 2
            + 3
            + 1
            + organism.config.memory_length * len(DIRECTIONS)
        )

        width = 2 * radius + 1
        food_index = radius * width + radius + 1
        energy_index = width**2 + 3

        assert len(perception) == expected_size
        assert perception[food_index] == 1
        assert perception[width**2 : width**2 + 3] == [0, 0, 0]
        assert perception[energy_index] == pytest.approx(0.5)

    def test_experience_buffer(self, monkeypatch):
        organism = create_organism()
        world = create_world()

        monkeypatch.setattr(organism.brain, "choose_action", lambda state, epsilon: 3)

        state, action, reward = organism.thoughtful_move(world, radius=2, epsilon=0.0)

        assert len(organism.experience_buffer) == 0

        organism.store_experience(state, action, reward, state.clone(), False)

        assert len(organism.experience_buffer) == 1

    def test_action_history(self, monkeypatch):
        organism = create_organism()
        world = create_world()

        def always_move_right(state, epsilon):
            return 3

        monkeypatch.setattr(organism.brain, "choose_action", always_move_right)

        for _ in range(organism.config.memory_length + 1):
            organism.thoughtful_move(world, radius=2, epsilon=0.0)

        assert len(organism.action_history) == 4
        assert all(action == 3 for action in organism.action_history)
        assert organism.encode_action_history() == (
            [0, 0, 0, 1] * organism.config.memory_length
        )
        organism.reset()
        assert len(organism.action_history) == 0
