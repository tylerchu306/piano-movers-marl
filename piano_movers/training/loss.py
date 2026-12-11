import torch


def calculate_mappo_loss(
    actor,
    critic,
    observations,
    global_states,
    actions,
    old_log_probabilities,
    actor_advantages,
    returns,
    clip_epsilon=0.2,
    entropy_coefficient=0.01,
    raw_actions=None,
):
    new_log_probabilities, entropy = (
        actor.evaluate_actions(
            observations,
            actions,
            raw_actions=raw_actions,
        )
    )

    log_ratio = (
        new_log_probabilities
        - old_log_probabilities
    )
    probability_ratio = torch.exp(log_ratio)

    unclipped_objective = (
        probability_ratio
        * actor_advantages
    )

    clipped_ratio = torch.clamp(
        probability_ratio,
        1.0 - clip_epsilon,
        1.0 + clip_epsilon,
    )

    clipped_objective = (
        clipped_ratio
        * actor_advantages
    )

    actor_loss = -torch.min(
        unclipped_objective,
        clipped_objective,
    ).mean()

    actor_loss = (
        actor_loss
        - entropy_coefficient * entropy.mean()
    )

    predicted_values = critic(global_states)

    critic_loss = 0.5 * (
        predicted_values - returns
    ).square().mean()

    with torch.no_grad():
        approx_kl = ((probability_ratio - 1.0) - log_ratio).mean()
        clip_frac = (
            (probability_ratio - 1.0).abs() > clip_epsilon
        ).float().mean()

    return {
        "actor_loss": actor_loss,
        "critic_loss": critic_loss,
        "entropy": entropy.mean(),
        "ratio_mean": probability_ratio.mean(),
        "approx_kl": approx_kl,
        "clip_frac": clip_frac,
    }