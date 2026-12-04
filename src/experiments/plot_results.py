import csv
import matplotlib.pyplot as plt
from pathlib import Path
import statistics


def load_results(path):
    steps = []
    food = []
    with open(path, newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            steps.append(int(row["step"]))
            food.append(float(row["food"]))
    return steps, food


def visualize_plot_results():
    all_steps = []
    all_food = []
    for file in sorted(Path("results").glob("dqn_seed_*.csv")):
        steps, food = load_results(file)
        all_steps.append(steps)
        all_food.append(food)

    if len(all_steps) < 2:
        raise ValueError("At least two training runs are required")

    steps = all_steps[0]
    if any(run_steps != steps for run_steps in all_steps):
        raise ValueError("Training steps do not match")

    mean_food = [statistics.mean(food_list) for food_list in zip(*all_food)]

    stdev_food = [statistics.stdev(food_list) for food_list in zip(*all_food)]

    plt.plot(steps, mean_food, marker="o")
    plt.fill_between(
        steps,
        [m - s for m, s in zip(mean_food, stdev_food)],
        [m + s for m, s in zip(mean_food, stdev_food)],
        alpha=0.2,
    )
    plt.xlabel("Training Steps")
    plt.ylabel("Average Food per 1000 Evaluation Steps")
    plt.title("Learning Curve")
    plt.grid(True)
    plt.savefig("results/learning_curve.png")
    plt.show()


if __name__ == "__main__":
    visualize_plot_results()
