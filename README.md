# CREATION-CONSTRUCTION-CYCLE-2-PRIME

CrossDL and WalkerDRL implement the first software simulation stages of the
[Prime proposal](FINAL_PROPOSAL__PRIME_FILE_%20%2836%29.pdf). A virtual camera moves
over a changing 2D field, learns to reconstruct what it observes, and uses that
observer to learn where and how to take its next reading.

## Run the experiment

Use Python 3.10 or later.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
crossdl --seed 7 --output report.json
```

Use `crossdl --smoke` to run a short check and print its JSON report. On Linux
or Windows, you can install a smaller CPU-only PyTorch build before installing
the package.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3"
```

## What runs

| Proposal component | Implementation |
| --- | --- |
| Exploring starts and synchronization (pp. 6–8) | Random starts and actions collect noisy camera readings and clean targets at the same time and grid position. Each camera sees a limited part of the field, with a wide or focused lens. |
| CrossDL and lens construction (pp. 7–9, 12–13) | A convolutional encoder and GRU use recent frames to reconstruct the current patch and forecast the center value at the next tick. Validation loss chooses the observation history and whether to add a convolutional layer. |
| WalkerDRL and reward configuration (pp. 6–8, 12–13) | PPO trains an actor–critic to choose a movement and lens from the observer's features. Reward uses the change in generation loss, the new loss, and movement and lens costs. Two reward settings compete on a common validation objective. |
| First practical simulation stage (p. 15) | A manually constructed 2D simulator supplies the field, a moving band of sensor interference, and imperfect motion. The camera reports local interference estimates alongside its readings. The policy receives observer features and predictions. Simulator labels are used to train and score the system. |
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

The five StarSystem domains are wide sensor readings and mask (`D1`), focused
readings and mask (`D2`), position and time (`D3`), CrossDL features and
predictions (`D4`), and clean current and next center values (`D5`). Each
multi-hop prediction uses the previous link's prediction as its input.

The experiment covers the manually crafted simulation described on p. 15.
The proposal also describes later engine integration, multi-observer
experiments, hardware deployment, and open research questions.

## Example results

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

## Tests

```sh
python -m unittest discover -s tests -v
```
