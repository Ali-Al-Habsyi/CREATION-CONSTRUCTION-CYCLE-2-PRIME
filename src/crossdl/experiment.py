"""Run the proposal's first simulation stages and measure held-out performance."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from .observer import ObserverConfig, explore, fit_observer, observer_data, score_observer
from .star import StarSystem, star_data
from .walker import RewardConfig, evaluate_walker, fit_walker
from .world import WorldConfig


@dataclass(frozen=True)
class ExperimentConfig:
    world: WorldConfig = WorldConfig()
    training_episodes: int = 48
    validation_episodes: int = 16
    test_episodes: int = 24
    observer_epochs: int = 16
    ppo_updates: int = 28
    ppo_batch_episodes: int = 8
    star_epochs: int = 20

    def __post_init__(self) -> None:
        counts = (
            self.training_episodes,
            self.validation_episodes,
            self.test_episodes,
            self.observer_epochs,
            self.ppo_updates,
            self.ppo_batch_episodes,
            self.star_epochs,
        )
        if min(counts) < 1:
            raise ValueError("Experiment episode, epoch, and update counts must be positive")


SMOKE_CONFIG = ExperimentConfig(
    world=WorldConfig(horizon=4),
    training_episodes=4,
    validation_episodes=2,
    test_episodes=2,
    observer_epochs=2,
    ppo_updates=2,
    ppo_batch_episodes=2,
    star_epochs=2,
)


def run_experiment(seed: int = 7, config: ExperimentConfig = ExperimentConfig()) -> dict:
    rng = np.random.default_rng(seed)
    scenario_count = config.training_episodes + config.validation_episodes + config.test_episodes
    scenarios = rng.choice(2**32, scenario_count, replace=False).tolist()
    train_end = config.training_episodes
    validation_end = train_end + config.validation_episodes
    train_seeds = scenarios[:train_end]
    validation_seeds = scenarios[train_end:validation_end]
    test_seeds = scenarios[validation_end:]
    observer_seed, walker_seed, star_seed = rng.integers(2**32, size=3).tolist()

    training = explore(config.world, train_seeds)
    validation = explore(config.world, validation_seeds)
    testing = explore(config.world, test_seeds)

    # Begin with one convolution, then try expanding the better history configuration.
    observer_trials = []
    finalists = []
    for stage in ("initial", "expansion"):
        if stage == "initial":
            candidates = [
                ObserverConfig(channels=(8,), history=history, dimensions=config.world.dimensions)
                for history in (1, 4)
            ]
        else:
            candidates = [
                replace(observer.config, channels=observer.config.channels + (12,), kernel_size=kernel)
                for kernel in (3, 5)
            ]
        for candidate in candidates:
            model, score = fit_observer(
                candidate, training, validation, epochs=config.observer_epochs, seed=observer_seed
            )
            observer_trials.append({"stage": stage, "config": asdict(candidate), **score})
            finalists.append((score["loss"], model))
        _, observer = min(finalists, key=lambda result: result[0])

    reference_reward = RewardConfig()
    policy_trials = []
    policies = []
    for name, reward in (
        ("quality", reference_reward),
        ("travel", replace(reference_reward, move_cost=0.04, focus_cost=0.02)),
    ):
        walker = fit_walker(
            observer,
            config.world,
            reward,
            updates=config.ppo_updates,
            episodes_per_update=config.ppo_batch_episodes,
            seed=walker_seed,
        )
        score, _ = evaluate_walker(
            walker, observer, config.world, reference_reward, validation_seeds
        )
        policy_trials.append({"name": name, "reward": asdict(reward), **score})
        policies.append((score["mean_return"], name, walker))
    _, policy_name, policy = max(policies, key=lambda result: result[0])

    learned_score, trajectory = evaluate_walker(
        policy, observer, config.world, reference_reward, test_seeds, record_trajectory=True
    )
    baselines = {}
    trajectories = {"trajectory": trajectory}
    for baseline in ("random", "stationary_wide", "stationary_focused"):
        record_baseline = config.world.dimensions == 3 and baseline == "random"
        baselines[baseline], baseline_path = evaluate_walker(
            baseline,
            observer,
            config.world,
            reference_reward,
            test_seeds,
            record_trajectory=record_baseline,
        )
        if record_baseline:
            trajectories["random_trajectory"] = baseline_path

    star = StarSystem(
        star_data(observer, config.world, train_seeds), epochs=config.star_epochs, seed=star_seed
    )
    starsystem_scores = star.score_inquiry(star_data(observer, config.world, test_seeds))
    return {
        "seed": seed,
        "config": asdict(config),
        "observer": {
            "selected": asdict(observer.config),
            "validation": observer_trials,
            "held_out": score_observer(observer, observer_data(testing, observer.config.history)),
        },
        "walker": {
            "selected_reward": policy_name,
            "scoring_reward": asdict(reference_reward),
            "validation": policy_trials,
            "held_out": {"ppo": learned_score, **baselines},
            "trajectory_seed": test_seeds[0],
            **trajectories,
        },
        "star_system": {
            "directed_links": len(star.links),
            "held_out_mse": starsystem_scores,
        },
    }
