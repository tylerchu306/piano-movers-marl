"""Launch the first interactive geometry checkpoint."""

from vmas import render_interactively

from piano_movers.scenarios.t_piano import Scenario


if __name__ == "__main__":
    render_interactively(
        Scenario(),
        control_two_agents=True,
        display_info=True,
        n_agents=4,
    )

