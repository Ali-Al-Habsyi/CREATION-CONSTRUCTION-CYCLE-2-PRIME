"""A simulated oculary moving over a time-varying scalar field."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray


class Lens(IntEnum):
    WIDE = 0
    FOCUSED = 1


# Preserve the planar action indices when extending to layer, row, column motion.
MOTIONS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
MOTIONS_3D = tuple((0, *motion) for motion in MOTIONS) + ((-1, 0, 0), (1, 0, 0))
ACTION_COUNT = len(MOTIONS) * len(Lens)
PATCH_SIZE = 5
PATCH_RADIUS = PATCH_SIZE // 2
OBSERVATION_CHANNELS = 4

FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class WorldConfig:
    size: int = 9
    horizon: int = 16
    slip_probability: float = 0.05
    dimensions: int = 2

    def __post_init__(self) -> None:
        if self.dimensions not in (2, 3):
            raise ValueError("The simulator supports 2 or 3 spatial dimensions")
        if self.size < PATCH_SIZE or self.horizon < 1:
            raise ValueError("The world must fit a camera patch and have a positive horizon")
        if not 0 <= self.slip_probability <= 1:
            raise ValueError("slip_probability must be between 0 and 1")

    @property
    def motions(self) -> tuple[tuple[int, ...], ...]:
        return MOTIONS if self.dimensions == 2 else MOTIONS_3D

    @property
    def action_count(self) -> int:
        return len(self.motions) * len(Lens)


@dataclass(frozen=True)
class Observation:
    tick: int
    position: tuple[int, ...]
    lens: Lens
    pixels: FloatArray


@dataclass(frozen=True)
class Target:
    patch: FloatArray
    mask: FloatArray
    next_center: np.float32


def action_index(motion: int, lens: Lens) -> int:
    return motion * len(Lens) + int(lens)


class FieldWorld:
    """A finite-horizon world with local vision and simulator-only labels."""

    def __init__(self, config: WorldConfig, seed: int):
        self.config = config
        self.reset(seed)

    def reset(self, seed: int) -> Observation:
        field_seed, motion_seed, sensor_seed = np.random.SeedSequence(seed).spawn(3)
        field_rng = np.random.default_rng(field_seed)
        self._motion_rng = np.random.default_rng(motion_seed)
        sensor_rng = np.random.default_rng(sensor_seed)
        self.tick = 0
        dimensions = self.config.dimensions
        self.position = tuple(map(int, field_rng.integers(self.config.size, size=dimensions)))
        self.lens = Lens.WIDE

        axis = np.linspace(0, 2 * np.pi, self.config.size, endpoint=False)
        coordinates = np.meshgrid(*([axis] * dimensions), indexing="ij")
        y, x = coordinates[-2:]
        z = coordinates[0] if dimensions == 3 else 0
        ticks = np.arange(self.config.horizon + 2).reshape((-1,) + (1,) * dimensions)
        phase = field_rng.uniform(0, 2 * np.pi, size=4)
        fields = (
            0.56 * np.sin(x + 0.65 * y + 0.9 * z + 0.16 * ticks + phase[0])
            + 0.30 * np.cos(1.5 * y - 0.7 * x + 1.2 * z - 0.22 * ticks + phase[1])
            + 0.14 * np.sin(2 * x - 2 * y + 2 * z + 0.32 * ticks + phase[2])
        ).astype(np.float32)
        # A moving interference band gives the camera quieter and noisier places to sample.
        band = (1 + np.sin(x - 0.7 * y - 0.85 * z + 0.22 * ticks[:-1] + phase[3])) / 2
        interference = 0.20 + 2.60 * band**2
        self._interference = self._pad((interference / 2.8).astype(np.float32))
        self._clean = self._pad(fields)
        self._readings = {}
        for lens, noise in ((Lens.WIDE, 0.62), (Lens.FOCUSED, 0.17)):
            errors = sensor_rng.normal(size=fields[:-1].shape) * interference * noise
            self._readings[lens] = self._pad((fields[:-1] + errors).astype(np.float32))
        self._in_bounds = self._pad(np.ones((self.config.size,) * dimensions, np.float32))
        self._focused_mask = np.zeros((PATCH_SIZE,) * dimensions, np.float32)
        self._focused_mask[(slice(1, -1),) * dimensions] = 1
        return self.observe()

    @property
    def done(self) -> bool:
        return self.tick == self.config.horizon

    def observe(self, lens: Lens | None = None) -> Observation:
        selected_lens = self.lens if lens is None else Lens(lens)
        bounds = self._crop(self._in_bounds)
        visible = bounds if selected_lens == Lens.WIDE else bounds * self._focused_mask
        readings = self._crop(self._readings[selected_lens][self.tick])
        interference = self._crop(self._interference[self.tick])
        lens_channel = np.full_like(bounds, int(selected_lens))
        pixels = np.stack((readings * visible, visible, lens_channel, interference * visible))
        return Observation(self.tick, self.position, selected_lens, pixels)

    def target(self) -> Target:
        center = tuple(coordinate + PATCH_RADIUS for coordinate in self.position)
        return Target(
            self._crop(self._clean[self.tick]).copy(),
            self._crop(self._in_bounds).copy(),
            self._clean[(self.tick + 1, *center)],
        )

    def step(self, action: int) -> Observation:
        if self.done:
            raise RuntimeError("Reset the world before stepping past the episode horizon")
        if not 0 <= action < self.config.action_count:
            raise ValueError(f"action must be between 0 and {self.config.action_count - 1}")
        motion, lens = divmod(action, len(Lens))
        if self._motion_rng.random() >= self.config.slip_probability:
            edge = self.config.size - 1
            self.position = tuple(
                max(0, min(edge, coordinate + displacement))
                for coordinate, displacement in zip(self.position, self.config.motions[motion])
            )
        self.lens = Lens(lens)
        self.tick += 1
        return self.observe()

    def _crop(self, field: FloatArray) -> FloatArray:
        window = tuple(slice(coordinate, coordinate + PATCH_SIZE) for coordinate in self.position)
        return field[window]

    def _pad(self, field: FloatArray) -> FloatArray:
        dimensions = self.config.dimensions
        padding = [(0, 0)] * (field.ndim - dimensions) + [(PATCH_RADIUS, PATCH_RADIUS)] * dimensions
        return np.pad(field, padding)
