from dataclasses import dataclass, field


@dataclass
class WorldConfig:
    width: int = 20
    height: int = 20
    initial_food: int = (width * height) * 0.1
    food_threshold: int = initial_food * 0.95
    food_refill: int = initial_food * 0.05


@dataclass
class OrganismConfig:
    max_energy: int = 100
    food_energy: int = 10
    move_energy: int = 1

    perception_radius: int = 4
    memory_length: int = 8


@dataclass
class DQNConfig:
    gamma: float = 0.9
    learning_rate: float = 0.001
    batch_size: int = 32
    replay_capacity: int = 1000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10000
    target_update_interval: int = 500

    hidden_size_1: int = 64
    hidden_size_2: int = 32


@dataclass
class RewardConfig:
    move: float = -0.05
    border: float = -0.6
    food: float = 2.0
    death: float = -3.0
    predator_death: float = -10.0


@dataclass
class SleepConfig:
    enabled: bool = True
    wake_duration: int = 100
    sleep_duration: int = 20


@dataclass
class PredatorConfig:
    enabled: bool = True
    detection_range: int = 6
    move_interval: int = 2
    policy: str = "chase"


@dataclass
class ExperimentConfig:
    world: WorldConfig = field(default_factory=WorldConfig)
    organism: OrganismConfig = field(default_factory=OrganismConfig)
    dqn: DQNConfig = field(default_factory=DQNConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    sleep: SleepConfig = field(default_factory=SleepConfig)
    predator: PredatorConfig = field(default_factory=PredatorConfig)
    training_steps: int = 10_000
    seed: int = 42
    evaluation_steps: int = 1000
    evaluation_interval: int = 1_000
