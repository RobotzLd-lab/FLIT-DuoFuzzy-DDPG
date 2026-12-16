<h1 align="center">FLIT* with DuoFuzzy-DDPG</h1>

<p align="center">
  <strong>Fuzzy Learning Informed Trees for high-dimensional motion planning</strong>
</p>

<p align="center">
  <a href="#how-it-works">Method</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="#dependencies-and-installation">Installation</a> ·
  <a href="#simple-usage">Usage</a> ·
  <a href="#models-and-code">Models and code</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="figures/paper/fuzzy-policy-overview.png"><img src="figures/paper/fuzzy-policy-overview.png" alt="FLIT* architecture, from valid and invalid samples to two fuzzy policies, shared-reward DDPG, and robot experiments" width="920"></a>
  <br>
  <sub>FLIT* overview from Figure 1 of the manuscript. Select the figure to see it at full resolution.</sub>
</p>

In a narrow passage, rejected samples reveal where the search is running into obstacles. **FLIT\*** uses that information to decide how many states to sample next and how many neighbors to query. Two Takagi–Sugeno–Kang (TSK) fuzzy actors make those decisions and learn from shared path-cost rewards via **Deep Deterministic Policy Gradient (DDPG)**.

## How it works

1. **Observe.** Both branches receive the global invalid-sample ratio and a clipped proxy for the informed-set volume. Each branch also gets its own local invalid-sample ratio.
2. **Adapt.** B-Net reads sample validity around the current best path to set the batch size. K-Net reads the neighborhood of the query state to choose a neighbor-count multiplier.
3. **Learn.** The two actors have separate critics. A validated path event contributes a shared reward, discounted from each branch's decision time.

<table>
  <tr>
    <td align="center"><strong>B-Net · Batch size</strong></td>
    <td align="center"><strong>K-Net · Neighbor multiplier</strong></td>
  </tr>
  <tr>
    <td><img src="figures/paper/b-net-tensor.png" alt="Trained B-Net tensor and defuzzified sample batch size" width="390"></td>
    <td><img src="figures/paper/k-net-tensor.png" alt="Trained K-Net tensor and defuzzified neighbor multiplier" width="390"></td>
  </tr>
</table>

<p align="center">
  <img src="figures/paper/shared-reward-timeline.png" alt="Timeline showing how the initial path and a later improvement credit B-Net and K-Net decisions at different delays" width="650">
  <br>
  <sub>Figure 2. The same path event credits the active B-Net and K-Net decisions according to their individual delays.</sub>
</p>

## Experiments

### Simulation

The manuscript evaluates four obstacle geometries in **4D, 8D, and 16D**, with 100 runs per planner and task. FLIT* achieved the lowest median time to the initial path and the lowest median final path cost among the tested planners on all 12 tasks.

<p align="center">
  <a href="figures/paper/simulation-benchmarks.png"><img src="figures/paper/simulation-benchmarks.png" alt="Simulation results for 12 tasks, with success rate and median best path cost plotted over time" width="920"></a>
  <br>
  <sub>Figure 5. Success rate and best path cost over time. Select the figure for the full-resolution plots.</sub>
</p>

<details>
  <summary>See the four obstacle geometries in 2D</summary>
  <br>
  <img src="figures/2d_scenes/four_2d_scenes.png" alt="Narrow Passage, Random Rectangles, Dividing Walls, and Goal Enclosure" width="900">
</details>

### Physical robots

| Task | Configuration space | FLIT* success |
| --- | --- | --- |
| Dual-arm tomato transfer | 12D | 47 of 50 (94%) |
| Unitree G1 shelf exchange | 14D | 32 of 50 (64%) |

<p align="center">
  <a href="figures/paper/physical-robot-results.png"><img src="figures/paper/physical-robot-results.png" alt="Real-robot motion sequences and success-rate and path-cost comparisons for the dual-arm and Unitree G1 tasks" width="850"></a>
  <br>
  <sub>Figure 6. Example motions and results from 50 trials per planner and task.</sub>
</p>

<details>
  <summary>Preview the interactive robot gallery</summary>
  <br>
  <img src="figures/flit-robot-experiments.jpg" alt="Screenshot of the project website's dual-arm tomato-transfer gallery" width="900">
</details>

## Dependencies and installation

Clone the repository and create a Python environment from the project root. Python 3.11 is a practical choice for the dependencies in [`requirements.txt`](requirements.txt).

```sh
git clone https://github.com/RobotzLd-lab/FLIT-DuoFuzzy-DDPG.git
cd FLIT-DuoFuzzy-DDPG
python -m venv .venv
```

Activate the environment and install the Python dependencies.

| Platform | Activation command |
| --- | --- |
| Linux or macOS | `source .venv/bin/activate` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |

```sh
python -m pip install -r requirements.txt
```

**Native planner and training.** The [DDPG benchmark build](ddpg_training/CMakeLists.txt) expects a C++17 compiler, CMake 3.10 or newer, Boost, Eigen3, OpenSSL, and ODE. It also expects the companion OMPL/PDT workspace, including the PDT build at `ompl/pdt/build-fuzzy`, the OMPL installation at `install/ompl`, and the `paper_training` preparation package. A fresh clone provides the Python entry point and exported models. Running native benchmarks or training requires those companion components.

## Simple usage

Run these commands from the repository root.

**Check the training interface**

```sh
python -m ddpg_training --help
```

**Inspect an exported fuzzy model**

```sh
python -c "import json; from pathlib import Path; model = json.loads(Path('models/rules/flit_fe14ef6e.model').read_text(encoding='utf-8')); print('Controllers:', ', '.join(model['controllers'])); print('Rules:', len(model['rule_order']))"
```

The example prints the B and K controllers and the number of fuzzy rules. To browse the available planner settings, open [`configs/planners/`](configs/planners/). With the native dependencies in place, `python -m ddpg_training preflight --help` shows the options for checking a training setup before starting a run.

## Models and code

| Collection | Files | Format |
| --- | ---: | --- |
| [Policy tables](models/tables/) | 12 | Binary tables (`.bin`) |
| [Fuzzy rule models](models/rules/) | 4 | Explicit rule models (`.model`) |

Each filename starts with `flit_` followed by the first eight characters of the model's SHA-256 hash. Keep each companion JSON file beside its model for the training and configuration metadata.

| Path | What to explore |
| --- | --- |
| [FLITstar.cpp](FLITstar.cpp) · [FLITstar.h](FLITstar.h) | Planner implementation and interface |
| [flitstar/](flitstar/) | Graph, search queues, and batch policy |
| [ddpg_training/](ddpg_training/) | DDPG agents, training scripts, and native workers |
| [configs/](configs/) | Planner presets, environments, and demo settings |
| [visualization/](visualization/) | 2D experiments and visualization scripts |
| [figures/](figures/) | Environment drawings, policy plots, and plotting scripts |

## Manuscript

*Duo-Branch Fuzzy System via DDPG with Shared Rewards for Batch and Neighbor Decisions in Motion Planning*. The architecture, tensor panels, reward timeline, and benchmark figures above come from the manuscript.

## Citation
