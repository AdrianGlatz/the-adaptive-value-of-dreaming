from simulation import create_simulation
from config import ExperimentConfig, WorldConfig


class TestSimulation:

    def test_initialization(self):
        config = ExperimentConfig(
            world=WorldConfig(
                width=10,
                height=8,
                initial_food=20
            )
        )

        simulation = create_simulation(config)

        assert simulation.world.width == config.world.width
        assert simulation.world.height == config.world.height
        assert len(simulation.world.foods) == config.world.initial_food
        assert len(simulation.organisms) == 1

        organism = simulation.organisms[0]
        assert organism.alive is True
        assert organism.energy == config.organism.max_energy

        assert simulation.steps == 0
        assert simulation.config is config

    def test_step(self, monkeypatch):
        config = ExperimentConfig(
            world=WorldConfig(
                width=5,
                height=5,
                initial_food=0,
                food_refill=0
            )
        )

        simulation = create_simulation(config)
        organism = simulation.organisms[0]

        def always_move_right(state, epsilon):
            return 3

        monkeypatch.setattr(
            organism.brain,
            "choose_action",
            always_move_right
        )
        reward = simulation.step()

        assert simulation.steps == 1
        assert (organism.x, organism.y) == (3, 2)
        assert organism.energy == config.organism.max_energy - config.organism.move_energy
        assert reward[0] == config.reward.move
        assert len(organism.experience_buffer) == 1


    def test_food_refill(self):
        config = ExperimentConfig(
                    world=WorldConfig(
                        width=5,
                        height=5,
                        initial_food=0,
                        food_refill=3,
                        food_threshold=0
                    )
                )

        simulation = create_simulation(config)

        assert len(simulation.world.foods) == config.world.initial_food

        simulation.step(training=False)

        assert len(simulation.world.foods) == config.world.initial_food + config.world.food_refill

    def test_auto_reset(self, monkeypatch):
            config = ExperimentConfig(
                        world=WorldConfig(
                            width=5,
                            height=5,
                            initial_food=0,
                            food_refill=0,
                            food_threshold=0
                        )
                    )
    
            simulation = create_simulation(config)
            organism = simulation.organisms[0]

            organism.alive = False
            organism.energy = 0
            organism.x = 0
            organism.y = 0
    
            def always_move_right(state, epsilon):
                return 3
            
            monkeypatch.setattr(
                organism.brain,
                "choose_action",
                always_move_right
            )
            reward = simulation.step(training=False, auto_reset=True)

            assert organism.alive is True
            assert (organism.x, organism.y) == (3, 2)
            assert organism.energy == config.organism.max_energy - config.organism.move_energy
            assert reward == [config.reward.move]
            assert simulation.steps == 1

    def test_evaluation_mode(self, monkeypatch):
        config = ExperimentConfig(
            world=WorldConfig(
                width=5,
                height=5,
                initial_food=0,
                food_threshold=0,
                food_refill=0
            )
        )

        simulation = create_simulation(config)
        organism = simulation.organisms[0]

        received_epsilons = []

        def always_move_right(state, epsilon):
            received_epsilons.append(epsilon)
            return 3

        monkeypatch.setattr(
            organism.brain,
            "choose_action",
            always_move_right
        )
        rewards = simulation.step(training=False)

        assert received_epsilons == [0.0]
        assert len(organism.experience_buffer) == 0
        assert (organism.x, organism.y) == (3, 2)
        assert rewards == [config.reward.move]
