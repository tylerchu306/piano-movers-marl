import torch

from piano_movers.training.loss import (
    calculate_mappo_loss,
)


class MAPPOTrainer:
    def __init__(
        self,
        actor,
        critic,
        actor_learning_rate=3e-4,
        critic_learning_rate=1e-3,
        ppo_epochs=4,
        minibatch_size=256,
        max_gradient_norm=0.5,
        entropy_coefficient=0.01,
        learning_rate_scale=1.0,
    ):
        self.actor = actor
        self.critic = critic

        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size
        self.max_gradient_norm = max_gradient_norm
        self.entropy_coefficient = entropy_coefficient

        self.actor_optimizer = torch.optim.Adam(
            actor.parameters(),
            lr=actor_learning_rate * learning_rate_scale,
            eps=1e-5,
        )

        self.critic_optimizer = torch.optim.Adam(
            critic.parameters(),
            lr=critic_learning_rate * learning_rate_scale,
            eps=1e-5,
        )

    def update(self, buffer):
        rollout_length = buffer.observations.shape[0]
        num_envs = buffer.observations.shape[1]

        total_samples = rollout_length * num_envs

        # Gộp chiều thời gian và môi trường,
        # nhưng giữ nguyên chiều 6 agent
        observations = buffer.observations.reshape(
            total_samples,
            buffer.num_agents,
            -1,
        )

        global_states = buffer.global_states.reshape(
            total_samples,
            -1,
        )

        actions = buffer.actions.reshape(
            total_samples,
            buffer.num_agents,
            -1,
        )

        raw_actions = (
            buffer.raw_actions.reshape(
                total_samples,
                buffer.num_agents,
                -1,
            )
            if getattr(buffer, "has_raw_actions", False)
            else None
        )

        log_probabilities = (
            buffer.log_probabilities.reshape(
                total_samples,
                buffer.num_agents,
                1,
            )
        )

        actor_advantages = (
            buffer.actor_advantages.reshape(
                total_samples,
                buffer.num_agents,
                1,
            )
        )

        returns = buffer.returns.reshape(
            total_samples,
            1,
        )

        metric_sums = {
            "actor_loss": 0.0,
            "critic_loss": 0.0,
            "entropy": 0.0,
            "ratio_mean": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
        }

        number_of_updates = 0

        for _ in range(self.ppo_epochs):
            indices = torch.randperm(
                total_samples,
                device=observations.device,
            )

            for start in range(
                0,
                total_samples,
                self.minibatch_size,
            ):
                batch_indices = indices[
                    start:start + self.minibatch_size
                ]

                losses = calculate_mappo_loss(
                    actor=self.actor,
                    critic=self.critic,
                    observations=observations[batch_indices],
                    global_states=global_states[batch_indices],
                    actions=actions[batch_indices],
                    old_log_probabilities=(
                        log_probabilities[batch_indices]
                    ),
                    actor_advantages=(
                        actor_advantages[batch_indices]
                    ),
                    returns=returns[batch_indices],
                    entropy_coefficient=self.entropy_coefficient,
                    raw_actions=(
                        raw_actions[batch_indices]
                        if raw_actions is not None
                        else None
                    ),
                )

                total_loss = (
                    losses["actor_loss"]
                    + losses["critic_loss"]
                )

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()

                total_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(),
                    self.max_gradient_norm,
                )

                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(),
                    self.max_gradient_norm,
                )

                self.actor_optimizer.step()
                self.critic_optimizer.step()

                for name in metric_sums:
                    metric_sums[name] += (
                        losses[name].detach().item()
                    )

                number_of_updates += 1

        return {
            name: value / number_of_updates
            for name, value in metric_sums.items()
        }
