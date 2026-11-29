from config import ExperimentConfig
from simulation import create_simulation
from evaluation import Evaluation

def print_results(title, results):
    print(f"\n{title}")
    print(f"{'Seed':<8} {'Reward':>10} {'Food':>8} {'Deaths':>8} {'Survival':>10}")
    print("-" * 50)

    for seed, result in results.items():
        survival = result["mean_survival"]
        survival = "-" if survival is None else f"{survival:.1f}"

        print(
            f"{seed:<8} "
            f"{result['total_reward']:>10.2f} "
            f"{result['food_count']:>8} "
            f"{result['death_count']:>8} "
            f"{survival:>10}"
        )


def run_experiment():
    config = ExperimentConfig()
    simulation = create_simulation(config)
    evaluation = Evaluation(simulation)

    agent = simulation.organisms[0]
    seeds = [101, 202, 303]

    results_before = evaluation.evaluate_multiple_seeds(agent, seeds)
    print_results("BEFORE TRAINING", results_before)

    for _ in range(config.training_steps):
        simulation.step(training=True)

    results_after = evaluation.evaluate_multiple_seeds(agent, seeds)
    print_results("AFTER TRAINING", results_after)


if __name__ == "__main__":
    run_experiment()
