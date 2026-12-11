import torch


class RolloutBuffer:
    def __init__(
        self,
        rollout_steps,
        num_envs,
        num_agents,
        observation_dim,
        global_state_dim,
        action_dim,
        device,
    ):
        self.rollout_steps = rollout_steps
        self.step = 0

        self.num_agents = num_agents    


        self.next_values = torch.zeros(
            rollout_steps,
            num_envs,
            1,
            device=device,
        )

        self.observations = torch.zeros(
            rollout_steps,
            num_envs,
            num_agents,
            observation_dim,
            device=device,
        )

        self.global_states = torch.zeros(
            rollout_steps,
            num_envs,
            global_state_dim,
            device=device,
        )

        self.actions = torch.zeros(
            rollout_steps,
            num_envs,
            num_agents,
            action_dim,
            device=device,
        )

        self.raw_actions = torch.zeros(
            rollout_steps,
            num_envs,
            num_agents,
            action_dim,
            device=device,
        )
        self.has_raw_actions = False

        self.log_probabilities = torch.zeros(
            rollout_steps,
            num_envs,
            num_agents,
            1,
            device=device,
        )

        self.rewards = torch.zeros(
            rollout_steps,
            num_envs,
            1,
            device=device,
        )

        self.values = torch.zeros(
            rollout_steps,
            num_envs,
            1,
            device=device,
        )

        self.terminated = torch.zeros(
            rollout_steps,
            num_envs,
            1,
            dtype=torch.bool,
            device=device,
        )

        self.truncated = torch.zeros(
            rollout_steps,
            num_envs,
            1,
            dtype=torch.bool,
            device=device,
        )
        
    def compute_gae(
        self,
        gamma=0.99,
        gae_lambda=0.95,
    ):
        raw_advantages = torch.zeros_like(self.rewards)

        gae = torch.zeros_like(self.rewards[0])

        for step in reversed(range(self.rollout_steps)):
            terminated = self.terminated[step].float()

            done = (
                self.terminated[step]
                | self.truncated[step]
            ).float()

            # Không bootstrap khi nhiệm vụ thực sự kết thúc
            bootstrap_mask = 1.0 - terminated

            # Không truyền GAE sang episode mới
            continuation_mask = 1.0 - done

            delta = (
                self.rewards[step]
                + gamma
                * self.next_values[step]
                * bootstrap_mask
                - self.values[step]
            )

            gae = (
                delta
                + gamma
                * gae_lambda
                * continuation_mask
                * gae
            )

            raw_advantages[step] = gae

        # Target dùng để huấn luyện Critic
        self.returns = raw_advantages + self.values

        # Chỉ chuẩn hóa advantage, không chuẩn hóa returns
        self.advantages = (
            raw_advantages - raw_advantages.mean()
        ) / (
            raw_advantages.std(unbiased=False) + 1e-8
        )

        # Share the team advantage across the agents in this environment.
        self.actor_advantages = (
            self.advantages
            .unsqueeze(2)
            .expand(
                -1,
                -1,
                self.num_agents,
                -1,
            )
        )


    def add(
        self,
        observations,
        global_states,
        actions,
        log_probabilities,
        rewards,
        values,
        terminated,
        truncated,
        *,
        next_values=None,
        raw_actions=None,
    ):
        if self.step >= self.rollout_steps:
            raise RuntimeError("Rollout buffer is full")

        self.observations[self.step].copy_(
            observations.detach()
        )

        self.global_states[self.step].copy_(
            global_states.detach()
        )

        self.actions[self.step].copy_(
            actions.detach()
        )
        if raw_actions is not None:
            self.raw_actions[self.step].copy_(
                raw_actions.detach()
            )
            self.has_raw_actions = True

        self.log_probabilities[self.step].copy_(
            log_probabilities.detach()
        )

        self.rewards[self.step].copy_(
            rewards.detach()
        )

        self.values[self.step].copy_(
            values.detach()
        )

        if next_values is None:
            self.next_values[self.step].zero_()
        else:
            self.next_values[self.step].copy_(next_values.detach())

        self.terminated[self.step].copy_(
            terminated.detach()
        )

        self.truncated[self.step].copy_(
            truncated.detach()
        )

        self.step += 1

    def reset(self):
        self.step = 0
        self.has_raw_actions = False

    @property
    def is_full(self):
        return self.step == self.rollout_steps
