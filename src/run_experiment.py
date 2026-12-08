import csv
from pathlib import Path

from config import ExperimentConfig
from simulation import create_simulation
from experiments.evaluation import Evaluation


def print_results(title, results):
    print(f"\n{title}")
    print(f"{'Seed':<8} {'Reward':>10} {'Food':>8} {'Deaths':>8} {'Survival':>8} {'Revisit':>8} {'Unique':>10}")
    print("-" * 50)

    for seed, result in results.items():
        survival = result["mean_survival"]
        survival = "-" if survival is None else f"{survival:.1f}"

        print(
            f"{seed:<8} "
            f"{result['total_reward']:>10.2f} "
            f"{result['food_count']:>8} "
            f"{result['death_count']:>8} "
            f"{survival:>8}"
            f"{result['revisit_ratio']:>8.3f} "
            f"{result['unique_position_ratio']:>10.3f}"
        )


def run_experiment(training_seed):
    config = ExperimentConfig(seed=training_seed)
    simulation = create_simulation(config)
    evaluation = Evaluation(simulation)

    agent = simulation.organisms[0]
    seeds = [101, 202, 303]

    results_before = evaluation.evaluate_multiple_seeds(agent, seeds)
    print_results("BEFORE TRAINING", results_before)

    history = []

    for step in range(config.training_steps + 1):
        if step > 0:
            simulation.step(training=True)

        if step % config.evaluation_interval == 0:
            results = evaluation.evaluate_multiple_seeds(agent, seeds)

            total_food = sum(result["food_count"] for result in results.values())
            average_food = total_food / len(results)

            average_revisit = sum(result["revisit_ratio"] for result in results.values()) / len(results)
            average_unique = sum(result["unique_position_ratio"] for result in results.values()) / len(results)

            history.append({"step": step, "food": average_food, "revisit": average_revisit, "unique": average_unique})
            print(f"Step: {step} | Average food: {average_food:.1f}"
                  f" | Average revisit: {average_revisit:.3f} | Average unique: {average_unique:.3f}")

    output_path = Path(f"results/dqn_seed_{training_seed}.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["step", "food", "revisit", "unique"])
        writer.writeheader()
        writer.writerows(history)

    results_after = evaluation.evaluate_multiple_seeds(agent, seeds)
    print_results("AFTER TRAINING", results_after)


if __name__ == "__main__":
    for seed in [123, 456, 789]:
        run_experiment(seed)
