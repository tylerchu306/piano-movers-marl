"""Train a full-course MapPolicy for full-T (stem=0.94) via DAgger warm-start + MAPPO RL."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import vmas
from tqdm import trange

from piano_movers.mappo_network import CentralizedCritic, SharedActor
from piano_movers.scenarios.t_piano import Scenario
from piano_movers.train_mappo import train as train_mappo
from experiments.e14_fullcourse.code.route_expert import RouteExpert, SETTINGS


def compute_discounted_returns(rewards_list, gamma=0.99):
    """Compute discounted returns [T, B, 1] from list of per-step rewards [B]."""
    T = len(rewards_list)
    B = rewards_list[0].shape[0]
    device = rewards_list[0].device
    returns = torch.zeros(T, B, 1, device=device)
    running = torch.zeros(B, device=device)
    for t in reversed(range(T)):
        running = rewards_list[t] + gamma * running
        returns[t, :, 0] = running
    return returns


@torch.no_grad()
def collect_dagger_rollout(env, scenario, route, actor, num_envs, *, expert_prob, noise_std, seed, desc="DAgger"):
    """Roll out mixture of actor and RouteExpert; label every visited state with expert action."""
    device = env.device
    torch.manual_seed(seed)
    obs = torch.stack(env.reset(seed=seed), dim=1)
    expert = RouteExpert(route, lookahead=22, search_window=100)
    expert.reset(num_envs, device=device)

    done = torch.zeros(num_envs, dtype=torch.bool, device=device)
    success = torch.zeros(num_envs, dtype=torch.bool, device=device)
    lengths = torch.zeros(num_envs, dtype=torch.long, device=device)
    ep_returns = torch.zeros(num_envs, device=device)

    obs_buf = []
    state_buf = []
    target_act_buf = []
    reward_buf = []
    alive_buf = []

    if actor is not None:
        actor.eval()

    for _ in trange(SETTINGS["max_steps"], desc=desc, unit="step", leave=False):
        alive = ~done
        g_state = scenario.global_state()
        expert_actions = expert.act(scenario)

        obs_buf.append(obs.cpu())
        state_buf.append(g_state.cpu())
        target_act_buf.append(expert_actions.cpu())
        alive_buf.append(alive.cpu())

        if actor is None:
            exec_actions = expert_actions.clone()
        else:
            policy_actions = actor.deterministic_action(obs)
            if expert_prob > 0.0:
                use_expert = (torch.rand(num_envs, device=device) < expert_prob)[:, None, None]
                if expert_prob < 1.0:
                    use_expert[0] = False
                exec_actions = torch.where(use_expert, expert_actions, policy_actions)
            else:
                exec_actions = policy_actions.clone()

        if noise_std > 0.0:
            noise = torch.randn_like(exec_actions) * noise_std
            noise[0] = 0.0
            exec_actions = (exec_actions + noise).clamp(-1.0, 1.0)

        exec_actions[done] = 0.0
        next_obs_list, rewards, terminated, truncated, _ = env.step(list(exec_actions.unbind(dim=1)))
        obs = torch.stack(next_obs_list, dim=1)

        step_r = torch.where(alive, rewards[0], 0.0)
        ep_returns += step_r
        reward_buf.append(step_r.cpu())
        lengths += alive.long()
        success |= terminated & alive
        done |= terminated | truncated
        if done.all():
            break

    returns = compute_discounted_returns(reward_buf, gamma=0.99)
    alive_mask = torch.stack(alive_buf, dim=0)
    all_obs = torch.stack(obs_buf, dim=0)[alive_mask]
    all_states = torch.stack(state_buf, dim=0)[alive_mask]
    all_acts = torch.stack(target_act_buf, dim=0)[alive_mask]
    all_rets = returns[alive_mask]

    stats = {
        "env0_success": bool(success[0].item()),
        "env0_steps": int(lengths[0].item()),
        "env0_stage": int(scenario.task_stage[0].item()),
        "env0_return": round(float(ep_returns[0].item()), 3),
        "success_count": int(success.sum().item()),
        "num_envs": num_envs,
        "mean_steps": round(float(lengths.float().mean().item()), 1),
        "mean_return": round(float(ep_returns.mean().item()), 3),
        "samples": int(all_obs.shape[0]),
    }
    return all_obs, all_states, all_acts, all_rets, stats


def fit_supervised(actor, critic, obs_data, state_data, act_data, ret_data, *, device, epochs, batch_size, lr):
    actor.train()
    critic.train()
    actor_opt = torch.optim.Adam(actor.parameters(), lr=lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=lr * 2.0)

    n = obs_data.shape[0]
    last_actor_loss = 0.0
    last_critic_loss = 0.0
    for _ in trange(epochs, desc="DAgger fit", unit="ep", leave=False):
        perm = torch.randperm(n)
        a_sum, c_sum, count = 0.0, 0.0, 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            b_obs = obs_data[idx].to(device, non_blocking=True)
            b_state = state_data[idx].to(device, non_blocking=True)
            b_act = act_data[idx].to(device, non_blocking=True)
            b_ret = ret_data[idx].to(device, non_blocking=True)

            pred_act = actor.deterministic_action(b_obs)
            a_loss = F.smooth_l1_loss(pred_act, b_act, beta=0.1)

            actor_opt.zero_grad()
            a_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            actor_opt.step()

            pred_val = critic(b_state)
            c_loss = 0.5 * F.mse_loss(pred_val, b_ret)
            critic_opt.zero_grad()
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_opt.step()

            a_sum += a_loss.item()
            c_sum += c_loss.item()
            count += 1
        last_actor_loss = a_sum / count
        last_critic_loss = c_sum / count
    return last_actor_loss, last_critic_loss


def save_checkpoint(path, actor, critic, scenario, completed_updates):
    torch.save(
        {
            "actor": {k: v.cpu() for k, v in actor.state_dict().items()},
            "critic": {k: v.cpu() for k, v in critic.state_dict().items()},
            "completed_updates": completed_updates,
            "attachment_mode": "fixed",
            "payload_type": SETTINGS["payload_type"],
            "curriculum_stage": SETTINGS["curriculum_stage"],
            "num_agents": scenario.n_agents,
            "observation_dim": scenario.observation_dim,
            "observation_mode": SETTINGS["observation_mode"],
            "map_shape": scenario.map_shape,
            "global_state_dim": scenario.global_state_dim,
            "action_dim": scenario.action_dim,
            "max_steps": SETTINGS["max_steps"],
            "agent_wall_penalty": SETTINGS["agent_wall_penalty"],
            "robot_progress_scale": SETTINGS["robot_progress_scale"],
            "time_penalty": SETTINGS["time_penalty"],
            "payload_mass_scale": SETTINGS["payload_mass_scale"],
            "stem_length": SETTINGS["stem_length"],
            "entropy_coefficient": 0.002,
            "seed": 0,
        },
        path,
    )


@torch.no_grad()
def eval_checkpoint(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    scenario = Scenario()
    env = vmas.make_env(scenario, num_envs=1, device=device, terminated_truncated=True, **SETTINGS)
    actor = SharedActor(scenario.observation_dim, scenario.action_dim, map_shape=scenario.map_shape).to(device)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()

    obs = torch.stack(env.reset(seed=0), dim=1)
    total_r = 0.0
    for step in range(1, SETTINGS["max_steps"] + 1):
        act = actor.deterministic_action(obs)
        nobs, rewards, term, trunc, _ = env.step(list(act.unbind(dim=1)))
        obs = torch.stack(nobs, dim=1)
        total_r += rewards[0][0].item()
        if term[0] or trunc[0]:
            break
    return {
        "checkpoint": str(checkpoint_path),
        "success": bool(term[0].item()),
        "stage": int(scenario.task_stage[0].item()),
        "steps": step,
        "return": round(float(total_r), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dagger-rounds", type=int, default=6)
    parser.add_argument("--mappo-updates", type=int, default=30)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/fullcourse"))
    args = parser.parse_args()
    if not 1 <= args.dagger_rounds <= 6:
        parser.error("--dagger-rounds must be between 1 and 6")
    if args.mappo_updates < 0 or args.num_envs < 1:
        parser.error("--mappo-updates must be nonnegative and --num-envs must be positive")
    if args.output_dir.exists():
        parser.error("--output-dir must point to a new directory")

    device = torch.device(args.device)
    print(f"Using device={device}, num_envs={args.num_envs}", flush=True)
    exp_dir = Path(__file__).resolve().parents[1]
    route_path = exp_dir / "smooth_route.json"
    route = torch.tensor(json.loads(route_path.read_text(encoding="utf-8"))["samples"], dtype=torch.float32)

    scenario = Scenario()
    env = vmas.make_env(scenario, num_envs=args.num_envs, device=device, terminated_truncated=True, **SETTINGS)
    torch.manual_seed(0)
    actor = SharedActor(scenario.observation_dim, scenario.action_dim, map_shape=scenario.map_shape).to(device)
    critic = CentralizedCritic(scenario.global_state_dim).to(device)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    obs_chunks, state_chunks, act_chunks, ret_chunks = [], [], [], []
    schedules = [
        (1.0, 0.12, 16, 1.5e-3),
        (0.40, 0.08, 12, 1.0e-3),
        (0.20, 0.06, 12, 8e-4),
        (0.0, 0.05, 12, 5e-4),
        (0.0, 0.04, 12, 3e-4),
        (0.0, 0.03, 12, 2e-4),
    ][: args.dagger_rounds]

    for r_idx, (exp_prob, noise_std, epochs, lr) in enumerate(schedules):
        rollout_actor = None if r_idx == 0 else actor
        o, s, a, ret, stats = collect_dagger_rollout(
            env, scenario, route, rollout_actor, args.num_envs,
            expert_prob=exp_prob, noise_std=noise_std, seed=100 + r_idx,
            desc=f"DAgger r{r_idx}",
        )
        obs_chunks.append(o)
        state_chunks.append(s)
        act_chunks.append(a)
        ret_chunks.append(ret)

        obs_all = torch.cat(obs_chunks, dim=0)
        state_all = torch.cat(state_chunks, dim=0)
        act_all = torch.cat(act_chunks, dim=0)
        ret_all = torch.cat(ret_chunks, dim=0)

        a_loss, c_loss = fit_supervised(
            actor, critic, obs_all, state_all, act_all, ret_all,
            device=device, epochs=epochs, batch_size=256, lr=lr,
        )
        print(
            f"[DAgger round {r_idx}] env0_succ={stats['env0_success']} "
            f"(stg={stats['env0_stage']}, steps={stats['env0_steps']}, ret={stats['env0_return']}) | "
            f"batch_succ={stats['success_count']}/{stats['num_envs']} | "
            f"dataset={len(obs_all)} | a_loss={a_loss:.5f} | c_loss={c_loss:.4f}",
            flush=True,
        )

    with torch.no_grad():
        actor.log_std.fill_(-1.6)  # std ≈ 0.20

    dagger_ckpt = args.output_dir / "dagger_init.pt"
    save_checkpoint(dagger_ckpt, actor, critic, scenario, completed_updates=0)
    dagger_eval = eval_checkpoint(dagger_ckpt, device)
    print(f"[Post-DAgger deterministic R3 eval] {dagger_eval}", flush=True)

    best = None
    if args.mappo_updates > 0:
        mappo_dir = args.output_dir / "mappo"
        train_args = argparse.Namespace(
            payload=SETTINGS["payload_type"],
            curriculum_stage=SETTINGS["curriculum_stage"],
            observation_mode=SETTINGS["observation_mode"],
            stem_length=SETTINGS["stem_length"],
            payload_mass_scale=SETTINGS["payload_mass_scale"],
            wall_penalty=SETTINGS["agent_wall_penalty"],
            robot_progress_scale=SETTINGS["robot_progress_scale"],
            time_penalty=SETTINGS["time_penalty"],
            entropy_coefficient=0.002,
            max_steps=SETTINGS["max_steps"],
            num_envs=args.num_envs,
            rollout_length=256,
            updates=args.mappo_updates,
            checkpoint_interval=5,
            checkpoint_dir=mappo_dir,
            init_checkpoint=dagger_ckpt,
            seed=0,
        )
        print("\n--- Starting MAPPO RL fine-tuning on unmodified Scenario ---", flush=True)
        train_mappo(train_args, progress=True, learning_rate_scale=0.25, device=str(device))

        for u in list(range(5, args.mappo_updates + 1, 5)) + ([args.mappo_updates] if args.mappo_updates % 5 else []):
            p = mappo_dir / f"mappo_update_{u}.pt"
            if p.exists():
                res = eval_checkpoint(p, device)
                print(f"[MAPPO u{u} deterministic R3 eval] {res}", flush=True)
                if res["success"] and (best is None or res["steps"] < best["steps"]):
                    best = res
    summary = {"dagger_eval": dagger_eval, "best_mappo_eval": best}
    (args.output_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSUMMARY: {summary}", flush=True)


if __name__ == "__main__":
    main()
