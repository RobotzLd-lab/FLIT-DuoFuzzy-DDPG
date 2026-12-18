<h1 align="center">FLIT* with DuoFuzzy-DDPG</h1>

<p align="center">
  <strong>Fuzzy Learning Informed Trees for high-dimensional motion planning</strong>
</p>

<p align="center">
  <a href="https://robotzld-lab.github.io/FLIT-DuoFuzzy-DDPG/"><img src="figures/readme/badges/website.svg" alt="Project website"></a>
  <a href="https://robotzld-lab.github.io/FLIT-DuoFuzzy-DDPG/#results"><img src="figures/readme/badges/experiments.svg" alt="Interactive experiments"></a>
  <a href="https://robotzld-lab.github.io/FLIT-DuoFuzzy-DDPG/#video"><img src="figures/readme/badges/video.svg" alt="Video"></a>
  <a href="https://robotzld-lab.github.io/FLIT-DuoFuzzy-DDPG/#paper"><img src="figures/readme/badges/paper.svg" alt="Paper"></a>
  <br>
  <a href="#how-it-works"><img src="figures/readme/badges/actors.svg" alt="2 fuzzy actors"></a>
  <a href="#models-and-code"><img src="figures/readme/badges/models.svg" alt="trained models"></a>
  <a href="#simulation"><img src="figures/readme/badges/simulation.svg" alt="12 simulation tasks"></a>
  <a href="#physical-robots"><img src="figures/readme/badges/robots.svg" alt="2 robot platforms"></a>
</p>

<p align="center">
  <img src="figures/readme/policy-response.gif" width="920" alt="As the local invalid-sample ratio rises from 10% to 20%, the model increases the sampling batch from 137 to 158 and reduces the neighbor multiplier from 1.777 to 1.483.">
</p>

A planner searching for a narrow opening faces two decisions. **How many new states should it sample? How many neighbors should it check?** A wall can make it worth sampling more states near the opening, even when many connections across the wall would fail.

FLIT\* uses rejected samples to inform both decisions. **B-Net** sets the size of the next batch. **K-Net** scales the number of neighbors to query at a vertex. Both are Takagi–Sugeno–Kang (TSK) fuzzy actors trained with **Deep Deterministic Policy Gradient (DDPG)**. They share rewards when the planner finds or improves a path.

[Installation](#dependencies-and-installation) · [Simple usage](#simple-usage) · [Method](#how-it-works) · [Experiments](#experiments) · [Models and code](#models-and-code) · [FAQ](#faq) · [Manuscript](#manuscript) · [Citation](#citation)

## Dependencies and installation

### Get the project

```sh
git clone https://github.com/RobotzLd-lab/FLIT-DuoFuzzy-DDPG.git
cd FLIT-DuoFuzzy-DDPG
```

**To try the policy below**, use Python 3.9 or newer from the repository root. The example runs on the CPU with the Python standard library. For a smaller download, save just [the example model](models/rules/flit_fe14ef6e.model) under `models/rules/` and keep its [metadata](models/rules/flit_fe14ef6e.model.json) alongside it.

### Set up the training environment

Create a virtual environment for NumPy, SciPy, and PyTorch. The version constraints are in [requirements.txt](requirements.txt).

```sh
python -m venv .venv
```

| Platform | Activate the environment |
| --- | --- |
| Linux / macOS | `source .venv/bin/activate` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |

```sh
python -m pip install -r requirements.txt
python -m ddpg_training --help
```

<details>
<summary><strong>Native planner and training prerequisites</strong></summary>

The [CMake build](ddpg_training/CMakeLists.txt) targets a companion OMPL/PDT research workspace. The public checkout includes the planner sources, training scripts, and model exports. Full training and native benchmarks also require the following components.

| Component | Expected setup |
| --- | --- |
| Toolchain | C++17 compiler, CMake 3.10 or newer, Python 3 |
| Libraries | Boost, Eigen3, OpenSSL, ODE, and system threads |
| OMPL | Local installation under `install/ompl` with the `ompl-1.5` include layout |
| PDT | Source tree at `ompl/pdt` and matching build at `ompl/pdt/build-fuzzy` |
| Training helpers | Companion `paper_training` package providing `agent` and `prepare` |

The Python requirements cover the numerical libraries. The companion workspace and helper package must be supplied separately.

</details>

## Simple usage

### Try the two actors

The animation above uses [`flit_fe14ef6e.model`](models/rules/flit_fe14ef6e.model). Hold the global invalid-sample ratio **G** at 0.10 and the informed-set volume proxy **I** at 0.50. Vary the local ratio **L** for both actors together to isolate its effect. During planning, each actor measures its own local ratio.

| Local invalid samples | Next batch, B | Neighbor multiplier, ψ<sub>K</sub> |
| ---: | ---: | ---: |
| 10% | 137 | 1.777× |
| 20% | 158 | 1.483× |
| 30% | 140 | 1.454× |

The orange curve shows the continuous batch output. The displayed batch size rounds it to the nearest integer. The green curve shows the multiplier applied to the planner's base neighbor count.

<details>
<summary><strong>Run the example in Python</strong> · standard library only</summary>

Paste the following into a Python notebook or save it as `try_policy.py` in the repository root and run `python try_policy.py`.

```python
import json
import math
from pathlib import Path

model = json.loads(Path("models/rules/flit_fe14ef6e.model").read_text(encoding="utf-8"))

def evaluate(branch, observation):
    actor = model["controllers"][branch]
    scores = []
    for rule in model["rule_order"]:
        score = 0.0
        for axis, label in enumerate(rule):
            center = actor["centers"][axis][label]
            sigma = actor["sigmas"][axis][label]
            score -= 0.5 * ((observation[axis] - center) / sigma) ** 2
        scores.append(score)

    peak = max(scores)
    weights = [math.exp(score - peak) for score in scores]
    values = actor["consequents"]
    return sum(w * v for w, v in zip(weights, values)) / sum(weights)

for local in (0.10, 0.20, 0.30):
    obs = (0.10, local, 0.50)
    batch = math.floor(evaluate("B", obs) + 0.5)
    multiplier = evaluate("K", obs)
    print(f"L={local:.2f}  B={batch}  K multiplier={multiplier:.3f}")
```

Expected output

```text
L=0.10  B=137  K multiplier=1.777
L=0.20  B=158  K multiplier=1.483
L=0.30  B=140  K multiplier=1.454
```

Try changing only the second coordinate in one call to `evaluate`. This lets you explore how a constrained query neighborhood can coexist with a relatively open path.

</details>

### Explore the training commands

```sh
python -m ddpg_training preflight --help
python -m ddpg_training train --help
python -m ddpg_training report --help
```

In a configured research workspace, start with `preflight` to build and calibrate the native workers. Use `status` to check readiness, then `train` to start or resume a run. The [command definitions](ddpg_training/__main__.py) document the configuration and output arguments for each stage.

## How it works

### From rejected samples to search decisions

Both branches observe **G**, the fraction of invalid samples among retained records, and **I**, a clipped estimate of the informed region's volume relative to the planning domain. Their third signal comes from different parts of the search.

| | B-Net | K-Net |
| --- | --- | --- |
| When it acts | The planner needs a new batch | A vertex requests neighbors |
| Local signal | Mean invalid fraction around the best path's states | Invalid fraction around the query vertex |
| Before the first path | Uses the start neighborhood | Uses the current query neighborhood |
| Output | Number of new samples | Multiplier for the neighbor query |

### Inside the fuzzy policy

Each actor assigns three Gaussian membership values to each of its three inputs. The **27 rules** cover every combination of low, medium, and high membership. Each rule contributes a learned value, weighted by its normalized firing strength.

<table>
  <tr>
    <td align="center"><strong>B-Net · Batch size</strong></td>
    <td align="center"><strong>K-Net · Neighbor multiplier</strong></td>
  </tr>
  <tr>
    <td><img src="figures/paper/b-net-tensor.png" alt="Trained B-Net tensor and defuzzified sample batch size" width="290"></td>
    <td><img src="figures/paper/k-net-tensor.png" alt="Trained K-Net tensor and defuzzified neighbor multiplier" width="290"></td>
  </tr>
</table>

<details>
<summary>Figure 1 · Complete planner architecture</summary>

<p align="center">
  <a href="figures/paper/fuzzy-policy-overview.png"><img src="figures/paper/fuzzy-policy-overview.png" alt="FLIT* architecture, from valid and invalid samples to two fuzzy policies, shared-reward DDPG, and robot experiments" width="920"></a>
  <br>
  <sub>FLIT* overview from Figure 1 of the manuscript. Select the figure to see it at full resolution.</sub>
</p>

</details>

### Shared rewards, separate decision times

A new batch may stay active across many neighbor queries. When the planner validates its first path or finds a shorter one, both actors receive credit for that event. Each actor discounts the reward from the time it made its own decision. In Figure 2, the first path credits B₁ and K₂. B₁ acted earlier, so it receives a smaller discount weight.

Each branch trains with its own critic and replay buffer. The [reward implementation](ddpg_training/src/objective.py) handles the decision intervals, and the [DDPG agent](ddpg_training/src/agent.py) manages actor and critic updates.

<details>
<summary>Figure 2 · Which decisions receive credit?</summary>

<p align="center">
  <img src="figures/paper/shared-reward-timeline.png" alt="Timeline showing how the initial path and a later improvement credit B-Net and K-Net decisions at different delays" width="650">
  <br>
  <sub>Figure 2. The same path event credits the active B-Net and K-Net decisions according to their individual delays.</sub>
</p>

</details>

## Experiments

### Simulation

The manuscript compares FLIT\* with RRT-Connect, Informed RRT\*, PRM\*, BIT\*, AIT\*, EIT\*, and FIT\*. Each planner ran **100 times per task** across four geometries in 4D, 8D, and 16D. FLIT\* found a path in all **1,200 runs** and achieved the lowest median time to the first path and lowest median final cost on each of the 12 tasks.

Two results illustrate the difference between finding a first path and refining it.

| Task | Metric | Best baseline | FLIT\* | Reduction |
| --- | --- | ---: | ---: | ---: |
| Goal Enclosure, 8D | Median time to first path | FIT\* · 55 ms | **15 ms** | 72.73% |
| Narrow Passage, 8D | Median cost at 3.5 s | EIT\* · 1.2379 | **0.6795** | 45.11% |

<details>
<summary><strong>All 12 simulation tasks</strong> · times, costs, and planning budgets</summary>

These are the FLIT\* medians from Table III. Each row uses the deadline in Figure 5. The simulation protocol counts unsolved trials as infinite time and cost when computing medians.

| Geometry | Dimension | Budget (s) | First path (s) | Initial cost | Final cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Narrow Passage | 4D | 2.5 | 0.0177 | 1.2866 | 0.4857 |
| Narrow Passage | 8D | 3.5 | 0.0117 | 2.1237 | 0.6795 |
| Narrow Passage | 16D | 5.0 | 0.0177 | 3.4753 | 2.3171 |
| Random Rectangles | 4D | 1.5 | 0.0705 | 1.5215 | 1.3236 |
| Random Rectangles | 8D | 6.0 | 0.1169 | 2.4983 | 1.8955 |
| Random Rectangles | 16D | 12.0 | 0.3490 | 5.2767 | 3.5035 |
| Dividing Walls | 4D | 2.0 | 0.0288 | 1.8688 | 0.9446 |
| Dividing Walls | 8D | 2.5 | 0.0315 | 2.7083 | 1.7116 |
| Dividing Walls | 16D | 3.0 | 0.0402 | 3.9800 | 2.6269 |
| Goal Enclosure | 4D | 1.5 | 0.0100 | 1.1236 | 0.7546 |
| Goal Enclosure | 8D | 3.0 | 0.0150 | 1.5185 | 0.9038 |
| Goal Enclosure | 16D | 6.0 | 0.0231 | 2.5108 | 2.0347 |

</details>

<details>
<summary>Figure 5 · Compare all eight planners over time</summary>

<p align="center">
  <a href="figures/paper/simulation-benchmarks.png"><img src="figures/paper/simulation-benchmarks.png" alt="Simulation results for 12 tasks, with success rate and median best path cost plotted over time" width="920"></a>
  <br>
  <sub>Figure 5. Success rate and best path cost over time. Select the figure for the full-resolution plots.</sub>
</p>

</details>

<details>
  <summary>See the four obstacle geometries in 2D</summary>
  <br>
  <img src="figures/2d_scenes/four_2d_scenes.png" alt="Narrow Passage, Random Rectangles, Dividing Walls, and Goal Enclosure" width="900">
</details>

### Physical robots

The dual-arm system moved a tomato around a support column and into a basket. The Unitree G1 exchanged two objects between shelves with both hands. Each planner had **50 trials per task**, with a 5 s budget for the dual-arm system and 8 s for the G1.

| Robot task | Metric | EIT\* | FIT\* | FLIT\* |
| --- | --- | ---: | ---: | ---: |
| Dual-arm · 12D | Paths found | 14/50 | 34/50 | **47/50** |
| | Median cost (rad) | 24.25 | 23.22 | **21.24** |
| Unitree G1 · 14D | Paths found | 19/50 | 19/50 | **32/50** |
| | Median cost (rad) | 36.98 | 32.86 | **31.29** |

FLIT\* reached a **94%** success rate on the dual-arm task and **64%** on the G1. Both rates exceeded the best baseline by 26 percentage points. Robot path costs use successful trials only and sum the joint-space distances between consecutive configurations.

<details>
<summary>Figure 6 · Robot motion sequences and path-cost distributions</summary>

<p align="center">
  <a href="figures/paper/physical-robot-results.png"><img src="figures/paper/physical-robot-results.png" alt="Real-robot motion sequences and success-rate and path-cost comparisons for the dual-arm and Unitree G1 tasks" width="850"></a>
  <br>
  <sub>Figure 6. Example motions and results from 50 trials per planner and task.</sub>
</p>

</details>

<details>
  <summary>Preview the interactive robot gallery</summary>
  <br>
  <a href="https://robotzld-lab.github.io/FLIT-DuoFuzzy-DDPG/#rx-robots"><img src="figures/flit-robot-experiments.jpg" alt="Open the interactive robot gallery on the FLIT* project website" width="900"></a>
</details>

## Models and code

### Choose an export

| Collection | Files | Stored policy | Interface |
| --- | ---: | --- | --- |
| [Explicit rules](models/rules/) | 4 | JSON with Gaussian centers, widths, and rule outputs | `fuzzy_rules_ddpg_v2` |
| [Binary tables](models/tables/) | 12 | Two 201 × 201 × 201 float32 grids with trilinear interpolation | `fuzzy_ddpg_v1` or `fuzzy_ddpg_v2` |

Use the explicit rules to inspect individual decisions. The table exports precompute the two actor outputs on a regular grid. The [native policy reader](ddpg_training/cpp/policy.h) checks the metadata and loads the table.

| Planner preset | Default export | Metadata |
| --- | --- | --- |
| [Rule-based](configs/planners/default_FLITSTAR_RULES_V2.json) | [`flit_fe14ef6e.model`](models/rules/flit_fe14ef6e.model) | [Rule settings](models/rules/flit_fe14ef6e.model.json) |
| [Table-based](configs/planners/default_FLITSTAR.json) | [`flit_a798f2fd.bin`](models/tables/flit_a798f2fd.bin) | [Table settings](models/tables/flit_a798f2fd.bin.json) |

When switching models, set `tensorFile` to the export path and match `modelInterface` to the companion JSON's `inference_contract`. Keep that JSON beside the model. The first eight characters of the model's SHA-256 digest identify the export in its filename.

### Repository guide

| Start here | What to look for |
| --- | --- |
| [FLITstar.h](FLITstar.h) · [FLITstar.cpp](FLITstar.cpp) | Planner interface and search loop |
| [Graph and queues](flitstar/) | Sampling, graph construction, and forward and reverse search |
| [Training](ddpg_training/src/training.py) · [Replay](ddpg_training/src/replay.py) | Episode processing, replay buffers, and training state |
| [Table export](ddpg_training/src/tables.py) | Grid construction, metadata, and inference checks |
| [Planner presets](configs/planners/) · [Environments](configs/contexts/) | Model selection and task geometry |
| [Visualization](visualization/NP2D_training/) · [Figures](figures/) | 2D experiments, plots, and source data |

## FAQ

**Why can a larger batch coincide with a smaller neighbor multiplier?**

Sampling more states can help locate a narrow opening. At a vertex close to a wall, many nearby states can lie on the other side of the obstacle. The separate local observations let the two actors respond differently.

**How does the multiplier become a neighbor count?**

The planner scales a graph-size-dependent base count by the K-Net output, rounds up, and caps the result at the number of available vertices. The same multiplier can produce different counts as the graph grows.

**Why does the policy take three inputs even on a 14D robot?**

The inputs summarize sampling outcomes and the informed region. Robot dimension changes how the planner represents and checks configurations. Each fuzzy actor still receives three scalars.

**What can I run with a fresh clone?**

The [policy example](#simple-usage) and command-line help work with Python alone. For full training, see the [native workspace requirements](#dependencies-and-installation).

## Manuscript

*Duo-Branch Fuzzy System via DDPG with Shared Rewards for Batch and Neighbor Decisions in Motion Planning*. Figures 1, 2, 5, and 6 and the simulation results in Table III are from this manuscript. The opening animation uses the exported policy linked in [Simple usage](#simple-usage).

## Citation
