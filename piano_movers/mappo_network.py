import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Normal


class MapPolicy(nn.Module):
    def __init__(self, map_shape, motion_dim, action_dim):
        super().__init__()
        self.map_shape = map_shape
        self.map_size = map_shape[0] * map_shape[1] * map_shape[2]
        self.encoder = nn.Sequential(
            nn.Conv2d(map_shape[0], 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 6)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(16 * 4 * 6 + motion_dim, 128),
            nn.Tanh(),
            nn.Linear(128, action_dim),
        )

    def forward(self, observations):
        maps = observations[..., :self.map_size].reshape(-1, *self.map_shape)
        encoded = self.encoder(maps)
        motion = observations[..., self.map_size:].reshape(maps.shape[0], -1)
        output = self.head(torch.cat((encoded, motion), dim=-1))
        return output.reshape(*observations.shape[:-1], output.shape[-1])


class SharedActor(nn.Module):
    def __init__(self, observation_dim=40, action_dim=2, *, map_shape=None):
        super().__init__()

        if map_shape is None:
            self.network = nn.Sequential(
                nn.Linear(observation_dim, 256),
                nn.Tanh(),
                nn.Linear(256, 256),
                nn.Tanh(),
                nn.Linear(256, action_dim),
            )
        else:
            channels, height, width = map_shape
            motion_dim = observation_dim - channels * height * width
            self.network = MapPolicy(map_shape, motion_dim, action_dim)

        # Một độ lệch chuẩn học được cho mỗi chiều action
        self.log_std = nn.Parameter(
            torch.full((action_dim,), -0.5)
        )

    def base_distribution(self, observations):
        mean = self.network(observations)

        log_std = self.log_std.clamp(-5.0, 2.0)
        std = log_std.exp().expand_as(mean)

        return Normal(mean, std)

    @staticmethod
    def _tanh_log_abs_det_jacobian(raw_actions):
        # Numerically stable log(1 - tanh(u)^2) without atanh clamping error.
        return 2.0 * (
            math.log(2.0)
            - raw_actions
            - F.softplus(-2.0 * raw_actions)
        )

    def _squashed_log_prob(self, base_distribution, raw_actions):
        log_prob = (
            base_distribution.log_prob(raw_actions)
            - self._tanh_log_abs_det_jacobian(raw_actions)
        )
        return log_prob.sum(dim=-1, keepdim=True)

    def sample_with_raw(self, observations):
        base_distribution = self.base_distribution(observations)
        raw_actions = base_distribution.rsample()
        actions = torch.tanh(raw_actions)
        log_probabilities = self._squashed_log_prob(
            base_distribution,
            raw_actions,
        )
        return actions, raw_actions, log_probabilities

    def sample(self, observations):
        actions, _, log_probabilities = self.sample_with_raw(observations)
        return actions, log_probabilities

    def evaluate_actions(self, observations, actions, raw_actions=None):
        base_distribution = self.base_distribution(observations)
        if raw_actions is None:
            clamped = actions.clamp(-0.999999, 0.999999)
            raw_actions = torch.atanh(clamped)

        log_probabilities = self._squashed_log_prob(
            base_distribution,
            raw_actions,
        )

        # Exact base Gaussian entropy plus squashing Jacobian term (lower variance).
        entropy_raw = base_distribution.rsample()
        entropy = (
            base_distribution.entropy()
            + self._tanh_log_abs_det_jacobian(entropy_raw)
        ).sum(dim=-1, keepdim=True)

        return log_probabilities, entropy

    def deterministic_action(self, observations):
        mean = self.network(observations)
        return torch.tanh(mean)



class CentralizedCritic(nn.Module):
    def __init__(self, global_state_dim=46):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(global_state_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )

    def forward(self, global_state):
        return self.network(global_state)
