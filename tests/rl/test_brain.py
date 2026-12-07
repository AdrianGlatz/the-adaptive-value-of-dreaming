from rl.brain import Brain
from config import DQNConfig, OrganismConfig
import torch
from agents.organism import Experience


def create_brain():
    organism_config = OrganismConfig()
    dqn_config = DQNConfig()

    input_size = (organism_config.perception_radius * 2 + 1) ** 2 + 1
    brain = Brain(dqn_config, input_size)
    return brain, input_size


class TestBrain:

    def test_forward(self):
        brain, input_size = create_brain()

        state = torch.zeros(input_size)
        q_values = brain(state)

        assert q_values.shape == (4,)

    def test_choose_action(self, monkeypatch):
        brain, input_size = create_brain()

        def fake_forward(state):
            return torch.tensor([0.2, 0.6, 0.9, -0.4])

        monkeypatch.setattr(brain, "forward", fake_forward)

        state = torch.zeros(input_size)
        action = brain.choose_action(state, epsilon=0.0)

        assert action == 2

    def test_train_batch(self):
        brain, input_size = create_brain()

        experience = Experience(
            state=torch.zeros(input_size),
            action=2,
            reward=5.0,
            next_state=torch.zeros(input_size),
            done=True,
        )

        batch = [experience] * 4

        bias_before = brain.online_network.output.bias.detach().clone()

        brain.train_batch(batch, gamma=0.9)

        assert not torch.equal(bias_before, brain.online_network.output.bias)

    def test_target_initialization(self):
        brain, _ = create_brain()

        for param_online, param_target in zip(
            brain.online_network.parameters(), brain.target_network.parameters()
        ):
            assert torch.equal(param_online, param_target)

    def test_target_frozen(self):
        brain, _ = create_brain()

        for param in brain.target_network.parameters():
            assert not param.requires_grad

    def test_target_update(self):
        brain, input_size = create_brain()

        experience = Experience(
            state=torch.zeros(input_size),
            action=2,
            reward=5.0,
            next_state=torch.zeros(input_size),
            done=True,
        )

        batch = [experience] * 4

        bias_before = brain.target_network.output.bias.detach().clone()

        brain.target_update_interval = 2

        
        brain.train_batch(batch, gamma=0.9)
        bias_after = brain.target_network.output.bias.detach().clone()
        assert torch.equal(bias_before, bias_after)

        brain.train_batch(batch, gamma=0.9)
        bias_after = brain.target_network.output.bias.detach().clone()
        assert not torch.equal(bias_before, bias_after)

        for param_online, param_target in zip(
                    brain.online_network.parameters(), brain.target_network.parameters()
                ):
                    assert torch.equal(param_online, param_target)
        
