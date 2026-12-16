# FLIT*

FLIT* builds on LIT* and uses a learned fuzzy policy to adapt sampling and search decisions during motion planning.

![Four 2D planning environments](figures/2d_scenes/four_2d_scenes.png)

## Planner

Start with [FLITstar.h](FLITstar.h) for the planner interface and [FLITstar.cpp](FLITstar.cpp) for the implementation. The [flitstar](flitstar/) directory contains the graph, search queues, and batch policy.

## Models and experiments

| Directory | Contents |
| --- | --- |
| [configs](configs/) | Planner settings, environments, and demo configurations |
| [models/tables](models/tables/) | 12 binary policy tables |
| [models/rules](models/rules/) | 4 explicit fuzzy rule models |
| [ddpg_training](ddpg_training/) | DDPG training scripts, native workers, and tests |
| [paper_training](paper_training/) | Planner preparation and observation code |
| [visualization](visualization/) | 2D experiments and visualization scripts |
| [figures](figures/) | Planning environments, policy diagrams, and plotting scripts |

Each model filename uses the first eight characters of its SHA-256 hash. Keep the accompanying JSON metadata beside the model file.
