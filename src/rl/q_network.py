import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, config, input_size, output_size):
        super().__init__()

        self.fc1 = nn.Linear(input_size, config.hidden_size_1)
        self.fc2 = nn.Linear(config.hidden_size_1, config.hidden_size_2)
        self.output = nn.Linear(config.hidden_size_2, output_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.output(x)
        return x

    