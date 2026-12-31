"""Train the shared masked policy against deterministic rule opponents."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.distributions import Categorical

from whist_ai.engine import WhistGame
from whist_ai.model import LearnedPolicy, PolicyNetwork, load_training_checkpoint, save_checkpoint
from whist_ai.policies import RulePolicy
from whist_ai.resources import wait_for_gpu, wait_for_memory
from whist_ai.simulator import GameController


def update_policy(policy: LearnedPolicy, optimizer: torch.optim.Optimizer, reward: float, epochs: int,
                  *, fixed_advantage: bool = False) -> float:
    if not policy.transitions:
        return 0.0
    losses = []
    target = torch.tensor(reward, dtype=torch.float32, device=policy.device)
    for _ in range(epochs):
        loss = torch.zeros((), device=policy.device)
        for state, phase, legal_indices, action, old_log_probability, old_value in policy.transitions:
            logits, value = policy.network(state, phase)
            mask = torch.full_like(logits, float("-inf"))
            mask[list(legal_indices)] = 0.0
            distribution = Categorical(logits=logits + mask)
            log_probability = distribution.log_prob(action)
            ratio = torch.exp(log_probability - old_log_probability.detach())
            advantage = target - (old_value if fixed_advantage else value.detach())
            clipped = torch.clamp(ratio, 0.8, 1.2) * advantage
            policy_loss = -torch.minimum(ratio * advantage, clipped)
            value_loss = 0.5 * (value - target).pow(2)
            loss = loss + policy_loss + value_loss
        loss = loss / len(policy.transitions)
        if not torch.isfinite(loss):
            raise ValueError("non-finite policy loss")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.network.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    policy.clear_transitions()
    return sum(losses) / len(losses)


def update_cardplay_vectorized(policy: LearnedPolicy, optimizer: torch.optim.Optimizer, reward: float, epochs: int) -> float:
    """Equivalent per-episode clipped update, evaluating the card decisions as a batch."""
    transitions = policy.transitions
    if not transitions:
        return 0.0
    if any(t[1] != "play" for t in transitions):
        raise ValueError("vectorized card-play update only supports card decisions")
    states = torch.stack([t[0] for t in transitions])
    actions = torch.stack([t[3] for t in transitions])
    old_log = torch.stack([t[4] for t in transitions]).detach()
    mask = torch.full((len(transitions), 52), float("-inf"), device=policy.device)
    for i, t in enumerate(transitions):
        mask[i, list(t[2])] = 0.0
    target = torch.tensor(reward, dtype=torch.float32, device=policy.device)
    losses = []
    for _ in range(epochs):
        logits, values = policy.network(states, "play")
        distribution = Categorical(logits=logits + mask)
        ratios = torch.exp(distribution.log_prob(actions) - old_log)
        advantage = target - values.detach()
        objective = torch.minimum(ratios * advantage, torch.clamp(ratios, 0.8, 1.2) * advantage)
        loss = (-objective + 0.5 * (values - target).square()).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.network.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    policy.clear_transitions()
    return sum(losses) / len(losses)


def legacy_setup(checkpoint, outputs, resume, role, seed, device, update_epochs):
    """Separate immutable inputs from new legacy diagnostics and checkpoints."""
    paths = [Path(p).resolve() for p in (checkpoint, *outputs)]
    if len(set(paths)) != len(paths) or any(p.exists() for p in paths):
        raise FileExistsError("choose distinct new outputs; use --resume for a checkpoint input")
    config = dict(seed=seed, device=device, update_epochs=update_epochs,
                  bordlaegger_reveal="after_opening_lead")
    torch.manual_seed(seed)
    if resume:
        network, data = load_training_checkpoint(resume, device=device)
        if data.get("policy_role") != role or data.get("config") != config:
            raise ValueError("incompatible legacy checkpoint role or training configuration")
    else:
        network = PolicyNetwork().to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=3e-4)
    start = 0
    if resume:
        optimizer.load_state_dict(data["optimizer"])
        torch.set_rng_state(data["torch_rng"].cpu())
        if device.startswith("cuda"):
            torch.cuda.set_rng_state_all([state.cpu() for state in data["cuda_rng"]])
        start = int(data["episode"])
    return LearnedPolicy(network, device=device), optimizer, start, config


def train(
    episodes: int,
    seed: int,
    checkpoint: Path,
    device: str,
    update_epochs: int,
    memory_limit: float,
    memory_resume: float,
    gpu_temperature_limit: float,
    gpu_temperature_resume: float,
    gpu_memory_limit: float,
    metrics_path: Path,
    decisions_path: Path,
    plot_every: int,
    resume: Path | None = None,
) -> None:
    graphs = metrics_path.parent / (metrics_path.stem + "_graphs")
    policy, optimizer, start_episode, config = legacy_setup(
        checkpoint, (metrics_path, decisions_path, graphs), resume, "shared_full_game", seed, device, update_epochs)
    graphs.mkdir(parents=True, exist_ok=False)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("x", newline="", encoding="utf-8") as metrics_file:
        metrics = csv.writer(metrics_file)
        metrics.writerow(("episode", "reward", "loss", "positive", "nonnegative"))
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    with decisions_path.open("x", newline="", encoding="utf-8") as decisions_file:
        decisions = csv.writer(decisions_file)
        decisions.writerow(("episode", "dealer", "contract", "declarer", "bid_history"))
    for episode in range(start_episode + 1, start_episode + episodes + 1):
        wait_for_memory(memory_limit, memory_resume)
        if device.startswith("cuda"):
            wait_for_gpu(gpu_temperature_limit, gpu_temperature_resume, gpu_memory_limit)
        game = WhistGame(seed=seed + episode, dealer=(seed + episode) % 4)
        opponents = [
            RulePolicy("conservative"),
            RulePolicy("balanced"),
            RulePolicy("aggressive"),
        ]
        controller = GameController(game, [policy, *opponents])
        rewards = controller.run()
        reward = float(rewards[0])
        loss = update_policy(policy, optimizer, reward, update_epochs)
        with metrics_path.open("a", newline="", encoding="utf-8") as metrics_file:
            csv.writer(metrics_file).writerow(
                (episode, reward, loss, int(reward > 0), int(reward >= 0))
            )
        bid_history = [
            {"player": decision.player, "action": decision.action}
            for decision in controller.decisions
            if decision.phase == "bidding"
        ]
        with decisions_path.open("a", newline="", encoding="utf-8") as decisions_file:
            csv.writer(decisions_file).writerow(
                (episode, game.dealer, game.current_bid, game.declarer, json.dumps(bid_history))
            )
        if episode == 1 or episode % 100 == 0:
            print(f"episode={episode} reward={reward:+.1f} loss={loss:.4f}", flush=True)
        if episode % 1000 == 0 and episode < start_episode + episodes:
            periodic = checkpoint.with_name(f"{checkpoint.stem}_{episode}{checkpoint.suffix}")
            save_checkpoint(policy.network, periodic, optimizer, episode, config=config)
        if episode % plot_every == 0:
            from training.plot_metrics import plot_bidding, plot_progress, plot_rewards

            plot_progress(metrics_path, graphs / "training_progress.png", 100)
            plot_rewards(graphs / "reward_structure.png")
            plot_bidding(decisions_path, graphs / "bidding_progress.png", 100)
            print(f"updated={graphs}", flush=True)
    save_checkpoint(policy.network, checkpoint, optimizer, start_episode + episodes, config=config)
    print(f"saved={checkpoint} metrics={metrics_path} decisions={decisions_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/whist_policy.pt"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--memory-limit", type=float, default=80.0)
    parser.add_argument("--memory-resume", type=float, default=75.0)
    parser.add_argument("--gpu-temperature-limit", type=float, default=80.0)
    parser.add_argument("--gpu-temperature-resume", type=float, default=70.0)
    parser.add_argument("--gpu-memory-limit", type=float, default=90.0)
    parser.add_argument("--metrics", type=Path, default=Path("graphs/training_metrics.csv"))
    parser.add_argument("--decisions", type=Path, default=Path("graphs/bidding_decisions.csv"))
    parser.add_argument("--plot-every", type=int, default=1000)
    args = parser.parse_args()
    if args.episodes <= 0 or args.update_epochs <= 0 or args.plot_every <= 0:
        raise ValueError("episodes, update epochs, and plot interval must be positive")
    train(
        args.episodes,
        args.seed,
        args.checkpoint,
        args.device,
        args.update_epochs,
        args.memory_limit,
        args.memory_resume,
        args.gpu_temperature_limit,
        args.gpu_temperature_resume,
        args.gpu_memory_limit,
        args.metrics,
        args.decisions,
        args.plot_every,
        args.resume,
    )


if __name__ == "__main__":
    main()
