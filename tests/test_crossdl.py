from dataclasses import replace
import math
import unittest

import numpy as np
import torch

from crossdl.experiment import SMOKE_CONFIG, run_experiment
from crossdl.observer import ObservationHistory, explore, generation_losses, observer_data
from crossdl.star import StarSystem
from crossdl.walker import RewardConfig, advantages
from crossdl.world import PATCH_RADIUS, FieldWorld, Lens, WorldConfig, action_index


class SimulatorTests(unittest.TestCase):
    def test_volumetric_camera_moves_through_depth_and_keeps_targets_aligned(self):
        config = WorldConfig(dimensions=3, horizon=2, slip_probability=0)
        world = FieldWorld(config, seed=37)
        initial = world.observe()
        self.assertEqual(config.action_count, 14)
        self.assertEqual(initial.pixels.shape, (4, 5, 5, 5))
        depth, row, column = initial.position
        motion = 5 if depth > 0 else 6
        displacement = -1 if depth > 0 else 1
        moved = world.step(action_index(motion, Lens.FOCUSED))
        self.assertEqual(moved.position, (depth + displacement, row, column))
        self.assertFalse(moved.pixels[1, 0].any())
        self.assertFalse(moved.pixels[1, -1].any())
        self.assertGreater(moved.pixels[1].sum(), 0)

        target = world.target()
        center = (PATCH_RADIUS,) * 3
        column_of_voxels = target.patch[:, PATCH_RADIUS, PATCH_RADIUS]
        valid_depths = target.mask[:, PATCH_RADIUS, PATCH_RADIUS].astype(bool)
        self.assertGreater(np.ptp(column_of_voxels[valid_depths]), 0)
        self.assertEqual(target.patch.shape, (5, 5, 5))
        world.step(action_index(0, Lens.WIDE))
        self.assertEqual(world.target().patch[center], target.next_center)

    def test_target_is_aligned_in_time_and_position(self):
        world = FieldWorld(WorldConfig(horizon=2, slip_probability=0), seed=37)
        initial = world.observe()
        focused = world.observe(Lens.FOCUSED)
        self.assertEqual((initial.tick, initial.position), (focused.tick, focused.position))
        self.assertLess(focused.pixels[1].sum(), initial.pixels[1].sum())
        target = world.target()

        after = world.step(action_index(0, Lens.FOCUSED))
        self.assertEqual(after.position, initial.position)
        self.assertEqual(after.tick, 1)
        self.assertEqual(after.lens, Lens.FOCUSED)
        self.assertEqual(world.target().patch[PATCH_RADIUS, PATCH_RADIUS], target.next_center)

        world.step(action_index(4, Lens.WIDE))
        self.assertTrue(world.done)
        with self.assertRaises(RuntimeError):
            world.step(action_index(0, Lens.WIDE))
        np.testing.assert_array_equal(world.reset(37).pixels, initial.pixels)

    def test_history_ends_at_label_tick_and_resets_between_episodes(self):
        episodes = explore(WorldConfig(horizon=2), [1, 2])
        history, patches, masks, forecasts = observer_data(episodes, 2)
        for episode_index, episode in enumerate(episodes):
            start = episode_index * len(episode)
            self.assertEqual(torch.count_nonzero(history[start, 0]).item(), 0)
            live_history = ObservationHistory(2)
            for tick, frame in enumerate(episode):
                index = start + tick
                torch.testing.assert_close(history[index], live_history.append(frame.observation))
                np.testing.assert_array_equal(patches[index].numpy(), frame.target.patch)
                np.testing.assert_array_equal(masks[index].numpy(), frame.target.mask)
                self.assertEqual(forecasts[index].item(), frame.target.next_center)


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    def test_loss_improvement_and_finite_horizon_returns(self):
        reward = RewardConfig(move_cost=0, focus_cost=0, loss_weight=0)
        self.assertAlmostEqual(reward.reward(0.6, 0.2, action_index(0, Lens.WIDE)), 0.4)
        self.assertAlmostEqual(reward.reward(0.2, 0.6, action_index(0, Lens.WIDE)), -0.4)
        rewards = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        values = torch.tensor([[0.5, 1.0], [2.0, 3.0]])
        result = advantages(rewards, values, discount=0.5, trace_decay=1.0)
        torch.testing.assert_close(result, torch.tensor([[1.5, 1.0], [3.0, 1.0]]))

    def test_volume_loss_averages_only_valid_voxels_for_each_sample(self):
        patch = torch.tensor([1.0, 3.0]).reshape(2, 1, 1, 1).expand(2, 2, 2, 2).clone()
        mask = torch.ones_like(patch)
        mask[:, 0] = 0
        patch[:, 0] = 100
        patch_mse, forecast_mse = generation_losses(
            patch, torch.tensor([2.0, 3.0]), torch.zeros_like(patch), mask, torch.zeros(2)
        )
        torch.testing.assert_close(patch_mse, torch.tensor([1.0, 9.0]))
        torch.testing.assert_close(forecast_mse, torch.tensor([4.0, 9.0]))

    def test_star_routes_compose_directional_links(self):
        source = torch.linspace(-1, 1, 40)[:, None]
        data = {"D1": source, "D2": 10 + source * 2, "D3": -3 + source * 5}
        star = StarSystem(data, epochs=4, seed=9)
        self.assertEqual(len(star.links), 6)
        via = star.predict(("D1", "D2"), source)
        composed = star.predict(("D2", "D3"), via)
        torch.testing.assert_close(star.predict(("D1", "D2", "D3"), source), composed)
        with self.assertRaises(ValueError):
            star.predict(("D1", "unknown"), source)

    def test_end_to_end_experiment_is_reproducible(self):
        result = run_experiment(seed=7, config=SMOKE_CONFIG)
        self.assertEqual(result, run_experiment(seed=7, config=SMOKE_CONFIG))
        self.assertEqual(len(result["observer"]["validation"]), 4)
        self.assertEqual(len(result["walker"]["validation"]), 2)
        self.assertEqual(len(result["walker"]["trajectory"]), SMOKE_CONFIG.world.horizon + 1)
        self.assertEqual(result["star_system"]["directed_links"], 20)
        self.assertEqual(len(result["star_system"]["held_out_mse"]), 5)
        for metrics in result["walker"]["held_out"].values():
            self.assertTrue(all(math.isfinite(value) for value in metrics.values()))
        route_metrics = result["star_system"]["held_out_mse"]
        self.assertTrue(all(math.isfinite(value) for value in route_metrics.values()))

    def test_volumetric_experiment_runs_end_to_end(self):
        config = replace(SMOKE_CONFIG, world=replace(SMOKE_CONFIG.world, dimensions=3))
        result = run_experiment(seed=7, config=config)
        self.assertEqual(result["observer"]["selected"]["dimensions"], 3)
        self.assertEqual(result["star_system"]["directed_links"], 20)
        self.assertEqual(len(result["star_system"]["held_out_mse"]), 5)
        walker = result["walker"]
        for name in ("trajectory", "random_trajectory"):
            trajectory = walker[name]
            self.assertEqual(len(trajectory), config.world.horizon + 1)
            for step in trajectory:
                self.assertEqual(len(step["position"]), 3)
                self.assertEqual(np.asarray(step["generated_patch"]).shape, (5, 5, 5))
        self.assertEqual(walker["trajectory"][0], walker["random_trajectory"][0])
        for metrics in result["walker"]["held_out"].values():
            self.assertTrue(all(math.isfinite(value) for value in metrics.values()))
            self.assertGreaterEqual(metrics["depth_move_fraction"], 0)
            self.assertLessEqual(metrics["depth_move_fraction"], metrics["move_fraction"])
        baselines = result["walker"]["held_out"]
        self.assertGreater(baselines["random"]["depth_move_fraction"], 0)
        self.assertEqual(baselines["stationary_focused"]["depth_move_fraction"], 0)


if __name__ == "__main__":
    unittest.main()
