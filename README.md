# CREATION-CONSTRUCTION-CYCLE-2-PRIME

CrossDL and WalkerDRL implement the first software simulation stages of the
[Prime proposal](FINAL_PROPOSAL__PRIME_FILE_%20%2836%29.pdf). A virtual camera moves
through a changing scalar field in 2D or 3D, learns to reconstruct what it
observes, and uses that observer to learn where and how to take its next reading.

## Run the experiment

Use Python 3.10 or later.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
crossdl --seed 7 --output report.json
```

The default is 2D. Run the full 3D experiment or a short 3D check with the
same command-line entry point.

```sh
crossdl --dimensions 3 --seed 7 --output report-3d.json
crossdl --dimensions 3 --smoke
```

Add `--smoke` in either mode for a short check. On Linux or Windows, you can
install a smaller CPU-only PyTorch build before installing the package.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3"
```

## What runs

| Proposal component | Implementation |
| --- | --- |
| Exploring starts and synchronization (pp. 6–8) | Random starts and actions collect noisy camera readings and clean targets at the same time and grid position. Each camera sees a limited part of the field, with a wide or focused lens. |
| CrossDL and lens construction (pp. 7–9, 12–13) | A convolutional encoder and GRU use recent frames to reconstruct the current patch and forecast the center value at the next tick. Validation loss chooses the observation history and whether to add a convolutional layer. |
| WalkerDRL and reward configuration (pp. 6–8, 12–13) | PPO trains an actor–critic to choose a movement and lens from the observer's features. Reward uses the change in generation loss, the new loss, and movement and lens costs. Two reward settings compete on a common validation objective. |
| First practical simulation stage (p. 15) | A 2D grid or 3D voxel simulator supplies the field, a moving band of sensor interference, and imperfect motion. The camera reports local interference estimates alongside its readings. The policy receives observer features and predictions. Simulator labels are used to train and score the system. |
| DL-StarSystem (p. 16) | Twenty learned directed links connect five synchronized domains. The report compares direct and two-hop paths to the target domain. |

The report includes observer validation and test errors, PPO and baseline
comparisons, a generated trajectory, and StarSystem route errors. Training and
calibration use different scenarios from the final evaluation. Patch error
averages only in-bounds cells. Forecast error compares the prediction with the
next tick at the same position. Return sums rewards across an episode. The
movement and focus fractions count **requested** actions, including moves that
slip or hit the edge.

Each trajectory row includes the generated patch, next-tick center forecast,
and selected action. The action number is twice the movement index plus the
lens index. Movement indices are stay, up, down, left, and right in order.
Wide is lens 0 and focused is lens 1. The first row records the initial view,
so its action and reward are empty.

In 3D, the default world is a 9 × 9 × 9 grid. The field and sensor interference
vary along all three axes and over time. The camera samples a 5 × 5 × 5 volume
with the wide lens or a 3 × 3 × 3 volume with the focused lens before boundary
masking. A Conv3D encoder and GRU reconstruct the 5 × 5 × 5 volume and predict
the next value at its center. Only in-bounds voxels contribute to the volume
error.

The report stores 3D coordinates in `[depth, row, column]` order. Movement
indices 5 and 6 decrease and increase depth, respectively, giving 14
movement–lens pairs. `depth_move_fraction` measures actual layer changes. The
PPO `trajectory` and `random_trajectory` start from the same held-out
scenario so their positions and generated volumes can be compared tick by tick.

The five StarSystem domains are wide sensor readings and mask (`D1`), focused
readings and mask (`D2`), position and time (`D3`), CrossDL features and
predictions (`D4`), and clean current and next center values (`D5`). Each
multi-hop prediction uses the previous link's prediction as its input.

The experiment covers the manually crafted simulation described on p. 15.
The proposal also describes later engine integration, multi-observer
experiments, hardware deployment, and open research questions.

## 2D example results

Held-out results from the default CPU experiment, rounded to four places.
Each seed uses 24 held-out episodes.

| Walker mean return (higher is better) | Seed 7 | Seed 23 |
| --- | ---: | ---: |
| PPO | -0.8464 | -1.1013 |
| Random actions | -1.2921 | -1.4884 |
| Stationary wide lens | -1.2281 | -1.4341 |
| Stationary focused lens | -0.8320 | -0.9583 |

| StarSystem target MSE (lower is better) | Seed 7 | Seed 23 |
| --- | ---: | ---: |
| D1 → D5 | 0.1452 | 0.1368 |
| D2 → D5 | 0.0244 | 0.0258 |
| D1 → D2 → D5 | 0.1331 | 0.1197 |
| D2 → D1 → D5 | 0.0755 | 0.0623 |
| D5 training-mean baseline | 0.2025 | 0.2226 |

## 3D example results

Full CPU runs with 24 held-out episodes per seed. Return is higher when the
policy scores better. MSE is lower when generation is more accurate.

| Held-out metric | Seed 7 | Seed 23 |
| --- | ---: | ---: |
| CrossDL volume MSE | 0.0396 | 0.0459 |
| CrossDL next-center MSE | 0.0272 | 0.0458 |
| PPO mean return | -0.8304 | -0.9120 |
| Random mean return | -0.9557 | -1.0990 |
| Stationary wide-lens mean return | -0.7681 | -0.8914 |
| Stationary focused-lens mean return | -0.8304 | -0.7993 |
| PPO depth-change fraction | 0.00% | 0.00% |
| Random depth-change fraction | 25.26% | 16.93% |

| StarSystem target MSE | Seed 7 | Seed 23 |
| --- | ---: | ---: |
| D1 → D5 | 0.0747 | 0.0813 |
| D2 → D5 | 0.0198 | 0.0262 |
| D1 → D2 → D5 | 0.0821 | 0.1025 |
| D2 → D1 → D5 | 0.0400 | 0.0531 |
| D5 training-mean baseline | 0.2238 | 0.2355 |

PPO scored higher than random actions on both seeds. The strongest stationary
lens scored higher than PPO, and the evaluated PPO policies stayed at their
starting depths.

## Tests

```sh
python -m unittest discover -s tests -v
```
