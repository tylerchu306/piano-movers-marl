import torch

from piano_movers.training.rollout_buffer import RolloutBuffer

## Test 1: terminated và truncated

def test_terminal_masks():
    # Bỏ qua constructor để tự đặt dữ liệu kiểm thử
    buffer = RolloutBuffer.__new__(RolloutBuffer)

    buffer.rollout_steps = 1
    buffer.num_agents = 6

    # Shape [T=1, num_envs=2, 1]
    buffer.rewards = torch.tensor([
        [[1.0], [1.0]]
    ])

    buffer.values = torch.tensor([
        [[0.5], [0.5]]
    ])

    buffer.next_values = torch.tensor([
        [[10.0], [2.0]]
    ])

    # Môi trường 0 kết thúc thật
    buffer.terminated = torch.tensor([
        [[True], [False]]
    ])

    # Môi trường 1 chỉ hết thời gian
    buffer.truncated = torch.tensor([
        [[False], [True]]
    ])

    buffer.compute_gae(
        gamma=0.99,
        gae_lambda=0.95,
    )

    print("Test 1 returns:", buffer.returns)
    print("Test 1 advantages:", buffer.advantages)
    print(
        "Test 1 actor advantages:",
        buffer.actor_advantages.shape,
    )

    expected_returns = torch.tensor([
        [[1.0], [2.98]]
    ])

    assert torch.allclose(
        buffer.returns,
        expected_returns,
        atol=1e-5,
    )

    assert buffer.advantages.shape == (1, 2, 1)
    assert buffer.actor_advantages.shape == (1, 2, 6, 1)

    assert torch.isfinite(buffer.advantages).all()
    assert torch.isfinite(buffer.returns).all()

    print("Terminal-mask test passed")


def test_backward_recursion():
    buffer = RolloutBuffer.__new__(RolloutBuffer)

    buffer.rollout_steps = 2
    buffer.num_agents = 6

    # Shape [T=2, num_envs=1, 1]
    buffer.rewards = torch.tensor([
        [[1.0]],
        [[1.0]],
    ])

    buffer.values = torch.zeros(2, 1, 1)
    buffer.next_values = torch.zeros(2, 1, 1)

    buffer.terminated = torch.zeros(
        2, 1, 1,
        dtype=torch.bool,
    )

    buffer.truncated = torch.zeros(
        2, 1, 1,
        dtype=torch.bool,
    )

    buffer.compute_gae(
        gamma=0.99,
        gae_lambda=0.95,
    )

    print("Test 2 returns:", buffer.returns)

    expected_returns = torch.tensor([
        [[1.9405]],
        [[1.0000]],
    ])

    assert torch.allclose(
        buffer.returns,
        expected_returns,
        atol=1e-4,
    )

    assert buffer.actor_advantages.shape == (2, 1, 6, 1)

    print("Backward-recursion test passed")




if __name__ == "__main__":
    test_terminal_masks()
    test_backward_recursion()

    print("All GAE tests passed")
