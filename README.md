<h1 align="center">FLIT* with DuoFuzzy-DDPG</h1>

<p align="center">
  <strong>Two fuzzy controllers for adaptive motion planning</strong>
</p>

<p align="center">
  <a href="#duofuzzy-ddpg">Method</a> ·
  <a href="#model-library">Models</a> ·
  <a href="#repository-guide">Code and experiments</a>
</p>

<p align="center">
  <img src="figures/flit-robot-experiments.jpg" alt="FLIT* project website showing the physical dual-arm tomato-transfer experiment and planner comparison" width="920">
</p>

FLIT* (Fuzzy Learning Informed Trees) builds on LIT* for sampling-based motion planning. Its **DuoFuzzy** policy uses two fuzzy controllers. **B** sets the sample batch size, and **K** adjusts how many neighbors the planner queries. **Deep Deterministic Policy Gradient (DDPG)** trains both branches with shared rewards from validated path improvements.

## DuoFuzzy-DDPG

The policy plots below show how each trained controller responds across its input space. They come from the same policy used in the 2D random-rectangles experiment.

<table>
  <tr>
    <td align="center"><strong>B controller</strong></td>
    <td align="center"><strong>K controller</strong></td>
  </tr>
  <tr>
    <td><img src="figures/RR2D_policy_cubes/RR2D_B_policy_cube.png" alt="Three-dimensional policy response for the B controller" width="440"></td>
    <td><img src="figures/RR2D_policy_cubes/RR2D_K_policy_cube.png" alt="Three-dimensional policy response for the K controller" width="440"></td>
  </tr>
</table>

<details>
  <summary>Explore the four 2D planning environments</summary>
  <br>
  <img src="figures/2d_scenes/four_2d_scenes.png" alt="Narrow Passage, Random Rectangles, Dividing Walls, and Goal Enclosure planning environments" width="920">
</details>

## Model library

| Collection | Files | Format |
| --- | ---: | --- |
| [Policy tables](models/tables/) | 12 | Binary tables (`.bin`) |
| [Fuzzy rule models](models/rules/) | 4 | Explicit rule models (`.model`) |

Each filename starts with `flit_` followed by the first eight characters of the model's SHA-256 hash. Keep each companion JSON file beside its model for the training and configuration metadata.

## Repository guide

| Path | What to explore |
| --- | --- |
| [FLITstar.cpp](FLITstar.cpp) · [FLITstar.h](FLITstar.h) | Planner implementation and interface |
| [flitstar/](flitstar/) | Graph, search queues, and batch policy |
| [ddpg_training/](ddpg_training/) | DDPG agents, training scripts, and native workers |
| [configs/](configs/) | Planner presets, environments, and demo settings |
| [visualization/](visualization/) | 2D experiments and visualization scripts |
| [figures/](figures/) | Environment drawings, policy plots, and plotting scripts |
