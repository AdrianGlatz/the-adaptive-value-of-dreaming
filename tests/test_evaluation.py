from evaluation import Evaluation
from simulation import create_simulation
from config import ExperimentConfig, WorldConfig, OrganismConfig
import pytest

def create_test_simulation(initial_food=0, max_energy=100):
    config = ExperimentConfig(
        world=WorldConfig(
            width=5,
            height=5,
            initial_food=initial_food,
            food_threshold=0,
            food_refill=0
        ),
        organism=OrganismConfig(max_energy=max_energy)
    )

    simulation = create_simulation(config)
    return simulation

class TestEvalauation:

    def test_evaluate_episode(self, monkeypatch):
        simulation = create_test_simulation()
        config = simulation.config
        evaluation = Evaluation(simulation)
        organism = simulation.organisms[0]

        def always_move_right(state, epsilon):
            return 3

        monkeypatch.setattr(
            organism.brain,
            "choose_action",
            always_move_right
        )

        result = evaluation.evaluate_episode(simulation, max_steps=2)

        assert result["total_reward"] == pytest.approx(2*config.reward.move)
        assert result["food_count"] == 0
        assert result["steps"] == 2
        assert result["died"] is False

    def test_evaluate_agent(self, monkeypatch):
        simulation = create_test_simulation(max_energy=2)
        config = simulation.config
        evaluation = Evaluation(simulation)
        organism = simulation.organisms[0]

        def always_move_right(state, epsilon):
            return 3

        monkeypatch.setattr(
            organism.brain,
            "choose_action",
            always_move_right
        )

        result = evaluation.evaluate_agent(simulation, steps=4)

        assert result["total_reward"] == pytest.approx(2*(config.reward.death +config.reward.move))
        assert result["mean_survival"] == pytest.approx(2.0)
        assert result["death_count"] == 2
        assert result["food_count"] == 0


    def test_evaluate_multiple_seeds(self):
        simulation = create_test_simulation(initial_food=5)
        evaluation = Evaluation(simulation)
        organism = simulation.organisms[0]
        seeds = [10, 20, 30]

        results = evaluation.evaluate_multiple_seeds(
            organism,
            seeds,
            steps=10
        )  

        assert set(results.keys()) == set(seeds)
        expected_keys = {
            "total_reward",
            "food_count",
            "death_count",
            "mean_survival"
        }

        for result in results.values():
            assert set(result.keys()) == expected_keys

    