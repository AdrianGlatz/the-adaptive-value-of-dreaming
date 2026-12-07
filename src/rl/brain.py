import random
import torch
import torch.nn as nn

from rl.q_network import QNetwork


class Brain(nn.Module):
    def __init__(self, config, input_size):
        super().__init__()

        self.online_network = QNetwork(config, input_size, 4)
        self.target_network = QNetwork(config, input_size, 4)

        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.requires_grad_(False)

        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(), lr=config.learning_rate
        )
        self.target_update_interval = config.target_update_interval
        self.update_count = 0

    def forward(self, x):
        return self.online_network(x)

    def choose_action(self, state, epsilon):

        if random.random() < epsilon:
            action = random.randrange(4)

        else:
            with torch.no_grad():
                q_values = self(state)
                action = torch.argmax(q_values).item()

        return action

    def train_batch(self, batch, gamma):
        states = torch.stack([exp.state for exp in batch])
        next_states = torch.stack([exp.next_state for exp in batch])

        actions = torch.tensor([exp.action for exp in batch], dtype=torch.long)
        rewards = torch.tensor([exp.reward for exp in batch], dtype=torch.float32)
        dones = torch.tensor([exp.done for exp in batch], dtype=torch.bool)

        predicted_q_values = self(states)
        selected_q_values = predicted_q_values.gather(1, actions.unsqueeze(1)).squeeze(
            1
        )

        with torch.no_grad():
            next_q_values = self.target_network(next_states)
            max_next_q = next_q_values.max(dim=1).values
            targets = rewards + gamma * max_next_q * (~dones).float()

        loss = ((selected_q_values - targets) ** 2).mean()

        # Update network weights
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.update_count += 1

        # Update target network if needed
        if self.update_count % self.target_update_interval == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())

        return loss.item()
