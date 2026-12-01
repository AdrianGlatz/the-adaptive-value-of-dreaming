import csv
import matplotlib.pyplot as plt

def visualize_plot_results():
    steps = []
    food = []
    with open("results/learning_curve.csv", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            steps.append(int(row["step"]))
            food.append(float(row["food"]))


    plt.plot(steps, food, marker="o")
    plt.xlabel("Training Steps")
    plt.ylabel("Average Food per 1000 Evaluation Steps")
    plt.title("Learning Curve")
    plt.grid(True)
    plt.savefig("results/learning_curve.png")
    plt.show()

if __name__ == "__main__":
    visualize_plot_results()