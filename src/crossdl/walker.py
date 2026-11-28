"""WalkerDRL navigation, lens selection, and on-policy PPO."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from .observer import FORECAST_WEIGHT, CrossDL, ObservationHistory, generation_losses
from .world import (
    ACTION_COUNT,
    FieldWorld,
    Lens,
    Observation,
    WorldConfig,
    action_index,
)


@dataclass(frozen=True)
class RewardConfig:
    improvement_weight: float = 1.0
    loss_weight: float = 1.0
    move_cost: float = 0.015
    focus_cost: float = 0.012

    def __post_init__(self) -> None:
        weights = (self.improvement_weight, self.loss_weight, self.move_cost, self.focus_cost)
        if not all(np.isfinite(weight) and weight >= 0 for weight in weights):
            raise ValueError("Reward weights and costs must be finite and nonnegative")

    def reward(self, before: float, after: float, action: int) -> float:
        motion, lens = divmod(action, len(Lens))
        return (
            self.improvement_weight * (before - after)
            - self.loss_weight * after
            - self.move_cost * bool(motion)
            - self.focus_cost * (lens == Lens.FOCUSED)
        )


class WalkerDRL(nn.Module):
    """A discrete actor-critic whose input comes from the CrossDL observer."""

    def __init__(self, feature_count: int, action_count: int = ACTION_COUNT):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(feature_count, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh()
        )
        self.actor = nn.Linear(64, action_count)
        self.critic = nn.Linear(64, 1)

    def forward(self, features: Tensor) -> tuple[Categorical, Tensor]:
        hidden = self.trunk(features)
        return Categorical(logits=self.actor(hidden)), self.critic(hidden).squeeze(-1)


@dataclass(frozen=True)
class Assessment:
    observation: Observation
    features: Tensor
    generated_patch: Tensor
    forecast: float
    patch_mse: float
    forecast_mse: float

    @property
    def loss(self) -> float:
        return self.patch_mse + FORECAST_WEIGHT * self.forecast_mse


class WalkerEpisode:
    def __init__(self, observer: CrossDL, config: WorldConfig, seed: int):
        if observer.config.dimensions != config.dimensions:
            raise ValueError("The observer and world must have the same spatial dimensions")
        self.observer = observer
        self.world = FieldWorld(config, seed)
        self.history = ObservationHistory(observer.config.history)
        self.current = self._assess(self.world.observe())

    def step(self, action: int, reward: RewardConfig) -> float:
        previous_loss = self.current.loss
        self.current = self._assess(self.world.step(action))
        return reward.reward(previous_loss, self.current.loss, action)

    @torch.no_grad()
    def _assess(self, observation: Observation) -> Assessment:
        history = self.history.append(observation)
        patch, forecast, latent = self.observer(history.unsqueeze(0))
        center = patch[(slice(None), *self.observer.center_index)]
        features = torch.cat((latent, center[:, None], forecast[:, None]), dim=-1)
        target = self.world.target()
        # Simulator labels score the action. The policy input is built entirely from vision.
        patch_mse, forecast_mse = generation_losses(
            patch,
            forecast,
            torch.from_numpy(target.patch),
            torch.from_numpy(target.mask),
            torch.tensor(target.next_center),
        )
        return Assessment(
            observation,
            features[0],
            patch[0],
            float(forecast[0]),
            float(patch_mse[0]),
            float(forecast_mse[0]),
        )


def advantages(
    rewards: Tensor, values: Tensor, *, discount: float = 0.97, trace_decay: float = 0.95
) -> Tensor:
    """Generalized advantage estimates for complete finite-horizon episodes."""
    estimates = torch.empty_like(rewards)
    next_value = torch.zeros_like(values[:, 0])
    next_estimate = torch.zeros_like(next_value)
    for step in reversed(range(rewards.shape[1])):
        residual = rewards[:, step] + discount * next_value - values[:, step]
        next_estimate = residual + discount * trace_decay * next_estimate
        estimates[:, step] = next_estimate
        next_value = values[:, step]
    return estimates


@torch.no_grad()
def _rollouts(
    policy: WalkerDRL,
    observer: CrossDL,
    config: WorldConfig,
    reward: RewardConfig,
    seeds: list[int],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    states, actions, log_probs, values, rewards = [], [], [], [], []
    for seed in seeds:
        episode = WalkerEpisode(observer, config, seed)
        for _ in range(config.horizon):
            features = episode.current.features
            distribution, value = policy(features)
            action = distribution.sample()
            states.append(features)
            actions.append(action)
            log_probs.append(distribution.log_prob(action))
            values.append(value)
            rewards.append(episode.step(int(action), reward))
    return (
        torch.stack(states),
        torch.stack(actions),
        torch.stack(log_probs),
        torch.stack(values).reshape(len(seeds), config.horizon),
        torch.tensor(rewards).reshape(len(seeds), config.horizon),
    )


def fit_walker(
    observer: CrossDL,
    config: WorldConfig,
    reward: RewardConfig,
    *,
    updates: int,
    episodes_per_update: int,
    seed: int,
) -> WalkerDRL:
    if min(updates, episodes_per_update) < 1:
        raise ValueError("PPO needs positive update and episode counts")
    torch.manual_seed(seed)
    scenario_rng = np.random.default_rng([seed, 2])
    policy = WalkerDRL(observer.config.hidden_size + 2, config.action_count)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.001)
    for _ in range(updates):
        seeds = scenario_rng.integers(0, 2**32, size=episodes_per_update).tolist()
        states, actions, original_log_probs, values, rewards = _rollouts(
            policy, observer, config, reward, seeds
        )
        estimates = advantages(rewards, values)
        returns = (values + estimates).flatten()
        estimates = estimates.flatten()
        estimates = (estimates - estimates.mean()) / estimates.std(unbiased=False).clamp_min(1e-8)

        for _ in range(4):
            for batch in torch.randperm(len(states)).split(64):
                distribution, values = policy(states[batch])
                ratio = (distribution.log_prob(actions[batch]) - original_log_probs[batch]).exp()
                gain = ratio * estimates[batch]
                clipped_gain = ratio.clamp(0.8, 1.2) * estimates[batch]
                actor_loss = -torch.minimum(gain, clipped_gain).mean()
                critic_loss = (values - returns[batch]).square().mean()
                entropy = distribution.entropy().mean()
                loss = actor_loss + 0.5 * critic_loss - 0.015 * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()
    return policy.eval()


def _trajectory_entry(assessment: Assessment, action: int | None, reward: float | None) -> dict:
    return {
        "tick": assessment.observation.tick,
        "position": assessment.observation.position,
        "lens": assessment.observation.lens.name.lower(),
        "action": action,
        "reward": reward,
        "generated_patch": assessment.generated_patch.tolist(),
        "forecast_center": assessment.forecast,
        "patch_mse": assessment.patch_mse,
        "forecast_mse": assessment.forecast_mse,
    }


@torch.no_grad()
def evaluate_walker(
    policy: WalkerDRL | str,
    observer: CrossDL,
    config: WorldConfig,
    reward: RewardConfig,
    seeds: list[int],
    *,
    record_trajectory: bool = False,
) -> tuple[dict[str, float], list[dict]]:
    if not seeds:
        raise ValueError("Evaluation needs at least one scenario")
    fixed_actions = {
        "stationary_wide": action_index(0, Lens.WIDE),
        "stationary_focused": action_index(0, Lens.FOCUSED),
    }
    if isinstance(policy, str) and policy not in ("random", *fixed_actions):
        raise ValueError(f"Unknown baseline {policy!r}")
    totals = dict.fromkeys(
        ("patch_mse", "forecast_mse", "loss", "mean_return", "move_fraction", "focus_fraction"),
        0.0,
    )
    is_volumetric = config.dimensions == 3
    if is_volumetric:
        totals["depth_move_fraction"] = 0.0
    trajectory = []
    for index, seed in enumerate(seeds):
        episode = WalkerEpisode(observer, config, seed)
        action_rng = np.random.default_rng([seed, 3])
        recording = record_trajectory and index == 0
        if recording:
            trajectory.append(_trajectory_entry(episode.current, None, None))
        for _ in range(config.horizon):
            if isinstance(policy, WalkerDRL):
                distribution, _ = policy(episode.current.features)
                action = int(distribution.logits.argmax())
            elif policy == "random":
                action = int(action_rng.integers(config.action_count))
            else:
                action = fixed_actions[policy]
            previous_position = episode.current.observation.position
            step_reward = episode.step(action, reward)
            motion, lens = divmod(action, len(Lens))
            totals["mean_return"] += step_reward
            totals["patch_mse"] += episode.current.patch_mse
            totals["forecast_mse"] += episode.current.forecast_mse
            totals["loss"] += episode.current.loss
            totals["move_fraction"] += bool(motion)
            totals["focus_fraction"] += lens == Lens.FOCUSED
            if is_volumetric:
                totals["depth_move_fraction"] += (
                    previous_position[0] != episode.current.observation.position[0]
                )
            if recording:
                trajectory.append(_trajectory_entry(episode.current, action, step_reward))
    metrics = {key: total / (len(seeds) * config.horizon) for key, total in totals.items()}
    metrics["mean_return"] = totals["mean_return"] / len(seeds)
    return metrics, trajectory
