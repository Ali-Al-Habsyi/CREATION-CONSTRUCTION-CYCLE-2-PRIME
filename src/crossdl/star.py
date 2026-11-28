"""Train directional interlinks on synchronized domain data."""

from itertools import permutations

import numpy as np
import torch
from torch import Tensor, nn

from .observer import CrossDL, ObservationHistory
from .world import ACTION_COUNT, PATCH_RADIUS, FieldWorld, Lens, WorldConfig

INQUIRY_ROUTES = (
    ("D1", "D5"),
    ("D2", "D5"),
    ("D1", "D2", "D5"),
    ("D2", "D1", "D5"),
)


@torch.no_grad()
def star_data(observer: CrossDL, config: WorldConfig, seeds: list[int]) -> dict[str, Tensor]:
    """Collect all five domains at the same episode, tick, and position."""
    rows: dict[str, list[Tensor]] = {f"D{node}": [] for node in range(1, 6)}
    for seed in seeds:
        world = FieldWorld(config, seed)
        actions = np.random.default_rng([seed, 4])
        history = ObservationHistory(observer.config.history)
        observation = world.observe()
        while True:
            for node, lens in (("D1", Lens.WIDE), ("D2", Lens.FOCUSED)):
                pixels = world.observe(lens).pixels
                rows[node].append(torch.from_numpy(pixels[:2].flatten()))
            row, column = observation.position
            rows["D3"].append(
                torch.tensor(
                    [row / (config.size - 1), column / (config.size - 1), world.tick / config.horizon]
                )
            )
            patch, forecast, features = observer(history.append(observation).unsqueeze(0))
            rows["D4"].append(
                torch.cat((features[0], patch[:, PATCH_RADIUS, PATCH_RADIUS], forecast))
            )
            target = world.target()
            rows["D5"].append(
                torch.tensor([target.patch[PATCH_RADIUS, PATCH_RADIUS], target.next_center])
            )
            if world.done:
                break
            observation = world.step(int(actions.integers(ACTION_COUNT)))
    return {node: torch.stack(data) for node, data in rows.items()}


class StarSystem:
    """A complete directional graph of learned translations between domains."""

    def __init__(self, domains: dict[str, Tensor], *, epochs: int, seed: int):
        if not domains or epochs < 1:
            raise ValueError("A StarSystem needs at least one domain and a positive epoch count")
        if any(data.ndim != 2 or not data.numel() for data in domains.values()):
            raise ValueError("Each domain must contain a nonempty matrix")
        if len({len(data) for data in domains.values()}) != 1:
            raise ValueError("All domains must have the same synchronized sample count")

        torch.manual_seed(seed)
        self._mean = {node: data.mean(dim=0) for node, data in domains.items()}
        self._scale = {}
        for node, data in domains.items():
            std = data.std(dim=0, unbiased=False)
            self._scale[node] = torch.where(std > 1e-6, std, 1.0)
        self.links = {
            (source, target): nn.Sequential(
                nn.Linear(domains[source].shape[1], 32),
                nn.ReLU(),
                nn.Linear(32, domains[target].shape[1]),
            )
            for source, target in permutations(domains, 2)
        }
        if not self.links:
            return

        training = {
            node: (data - self._mean[node]) / self._scale[node] for node, data in domains.items()
        }
        optimizer = torch.optim.Adam(
            (parameter for link in self.links.values() for parameter in link.parameters()), lr=0.004
        )
        sample_count = len(next(iter(domains.values())))
        for _ in range(epochs):
            for batch in torch.randperm(sample_count).split(64):
                data = {node: values[batch] for node, values in training.items()}
                losses = [
                    (link(data[source]) - data[target]).square().mean()
                    for (source, target), link in self.links.items()
                ]
                optimizer.zero_grad()
                torch.stack(losses).sum().backward()
                optimizer.step()

    @torch.no_grad()
    def predict(self, path: tuple[str, ...], values: Tensor) -> Tensor:
        if not path or any(node not in self._mean for node in path):
            raise ValueError("A path must contain known domains")
        source, target = path[0], path[-1]
        if values.ndim != 2 or values.shape[1] != self._mean[source].numel():
            raise ValueError("Input values must match the starting domain's width")
        if any(left == right for left, right in zip(path, path[1:])):
            raise ValueError("Adjacent domains in a path must be distinct")
        if len(path) == 1:
            return values

        result = (values - self._mean[source]) / self._scale[source]
        for edge in zip(path, path[1:]):
            result = self.links[edge](result)
        return result * self._scale[target] + self._mean[target]

    def score_inquiry(self, data: dict[str, Tensor]) -> dict[str, float]:
        scores = {}
        for path in INQUIRY_ROUTES:
            prediction = self.predict(path, data[path[0]])
            scores[" -> ".join(path)] = float((prediction - data[path[-1]]).square().mean())
        scores["D5 training mean"] = float((self._mean["D5"] - data["D5"]).square().mean())
        return scores
