"""CrossDL vision encoder, recurrent history, and field generation."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from .world import (
    OBSERVATION_CHANNELS,
    PATCH_RADIUS,
    PATCH_SIZE,
    FieldWorld,
    FloatArray,
    Observation,
    Target,
    WorldConfig,
)

FORECAST_WEIGHT = 0.25


@dataclass(frozen=True)
class ObserverConfig:
    channels: tuple[int, ...] = (8, 12)
    kernel_size: int = 3
    history: int = 4
    hidden_size: int = 32
    dimensions: int = 2

    def __post_init__(self) -> None:
        if self.dimensions not in (2, 3):
            raise ValueError("The observer supports 2 or 3 spatial dimensions")
        if not self.channels or min(self.channels) < 1 or min(self.history, self.hidden_size) < 1:
            raise ValueError("An observer needs positive channel, history, and hidden sizes")
        if not 1 <= self.kernel_size <= PATCH_SIZE or self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd and fit the camera patch")


class CrossDL(nn.Module):
    """Extract spatial features per frame, then integrate them through time."""

    def __init__(self, config: ObserverConfig):
        super().__init__()
        self.config = config
        self.patch_shape = (PATCH_SIZE,) * config.dimensions
        self.center_index = (PATCH_RADIUS,) * config.dimensions
        patch_cells = PATCH_SIZE ** config.dimensions
        convolution = nn.Conv2d if config.dimensions == 2 else nn.Conv3d
        layers: list[nn.Module] = []
        inputs = OBSERVATION_CHANNELS
        for outputs in config.channels:
            layers.extend(
                [
                    convolution(inputs, outputs, config.kernel_size, padding=config.kernel_size // 2),
                    nn.ReLU(),
                ]
            )
            inputs = outputs
        layers.extend(
            [nn.Flatten(), nn.Linear(inputs * patch_cells, config.hidden_size), nn.ReLU()]
        )
        self.encoder = nn.Sequential(*layers)
        self.recurrent = nn.GRU(config.hidden_size, config.hidden_size, batch_first=True)
        self.decoder = nn.Linear(config.hidden_size, patch_cells + 1)

    def forward(self, history: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, steps = history.shape[:2]
        encoded = self.encoder(history.flatten(0, 1))
        _, hidden = self.recurrent(encoded.reshape(batch, steps, -1))
        features = hidden[-1]
        output = self.decoder(features)
        patch = output[:, :-1].reshape(batch, *self.patch_shape)
        return patch, output[:, -1], features


@dataclass(frozen=True)
class SynchronizedFrame:
    observation: Observation
    target: Target


class ObservationHistory:
    def __init__(self, length: int):
        if length < 1:
            raise ValueError("Observation history needs at least one frame")
        self._frames: deque[FloatArray] = deque(maxlen=length)
        self._length = length

    def append(self, observation: Observation) -> Tensor:
        self._frames.append(observation.pixels)
        padding = [np.zeros_like(observation.pixels)] * (self._length - len(self._frames))
        return torch.from_numpy(np.stack([*padding, *self._frames]))


def explore(config: WorldConfig, seeds: list[int]) -> list[list[SynchronizedFrame]]:
    """Sample random starts and actions, indexing each label at its observation."""
    episodes = []
    for seed in seeds:
        world = FieldWorld(config, seed)
        actions = np.random.default_rng([seed, 1])
        episode = [SynchronizedFrame(world.observe(), world.target())]
        while not world.done:
            observation = world.step(int(actions.integers(config.action_count)))
            episode.append(SynchronizedFrame(observation, world.target()))
        episodes.append(episode)
    return episodes


def observer_data(
    episodes: list[list[SynchronizedFrame]], history_length: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    histories, patches, masks, forecasts = [], [], [], []
    for episode in episodes:
        history = ObservationHistory(history_length)
        for frame in episode:
            histories.append(history.append(frame.observation))
            patches.append(frame.target.patch)
            masks.append(frame.target.mask)
            forecasts.append(frame.target.next_center)
    return (
        torch.stack(histories),
        torch.from_numpy(np.stack(patches)),
        torch.from_numpy(np.stack(masks)),
        torch.tensor(forecasts, dtype=torch.float32),
    )


def generation_losses(
    patch: Tensor, future: Tensor, target: Tensor, mask: Tensor, next_center: Tensor
) -> tuple[Tensor, Tensor]:
    error = torch.where(mask.bool(), (patch - target).square(), 0)
    spatial_axes = tuple(range(1 - patch.ndim, 0))
    patch_mse = error.sum(dim=spatial_axes) / mask.sum(dim=spatial_axes)
    return patch_mse, (future - next_center).square()


@torch.no_grad()
def score_observer(
    model: CrossDL, data: tuple[Tensor, Tensor, Tensor, Tensor]
) -> dict[str, float]:
    history, target, mask, next_center = data
    patch, future, _ = model(history)
    patch_mse, forecast_mse = generation_losses(patch, future, target, mask, next_center)
    return {
        "patch_mse": float(patch_mse.mean()),
        "forecast_mse": float(forecast_mse.mean()),
        "loss": float((patch_mse + FORECAST_WEIGHT * forecast_mse).mean()),
    }


def fit_observer(
    config: ObserverConfig,
    training: list[list[SynchronizedFrame]],
    validation: list[list[SynchronizedFrame]],
    *,
    epochs: int,
    seed: int,
) -> tuple[CrossDL, dict[str, float]]:
    if epochs < 1:
        raise ValueError("Observer training needs at least one epoch")
    torch.manual_seed(seed)
    model = CrossDL(config)
    train = observer_data(training, config.history)
    valid = observer_data(validation, config.history)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    best_score = {"loss": float("inf")}
    best_weights = model.state_dict()
    for _ in range(epochs):
        for indices in torch.randperm(len(train[0])).split(64):
            history, target, mask, next_center = (values[indices] for values in train)
            patch, future, _ = model(history)
            patch_mse, forecast_mse = generation_losses(patch, future, target, mask, next_center)
            loss = (patch_mse + FORECAST_WEIGHT * forecast_mse).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        score = score_observer(model, valid)
        if score["loss"] < best_score["loss"]:
            best_score = score
            best_weights = {name: value.clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_weights)
    return model.eval(), best_score
