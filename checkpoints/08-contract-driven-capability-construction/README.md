# Checkpoint 8: first acquisition of missing capability

This experiment begins with an untrained arrangement. No competent controller,
demonstrations, intact responses, teacher actions or damage/recovery stage are
supplied. The runtime acquires input/output interfaces and, in the joint arm,
native component bindings from game feedback and its own component measurements.

[Read the paper](paper/shaping-gap-benchmark-viii.pdf) · [Complete results](results.json) · [Cost ledger](cost-ledger.json)

The task is the single-target ViZDoom Basic scenario, not the full Doom game.
The source fragment coefficients, random visual projection and random action
decoder remain fixed. PPO updates 110 interface values and 5 auxiliary critic
values. Interface learning is training; the pretrained coefficients are frozen.

## Fresh episode outcomes

| Runtime | Seed 81 | Seed82 | Seed83 | Total |
|---|---:|---:|---:|---:|
| Initial untrained arrangement | 27/100 | 33/100 | 26/100 | 86/300 |
| Interface acquisition, fixed bindings | 100/100 | 95/100 | 100/100 | 295/300 |
| Joint interface/binding construction | 99/100 | 97/100 | 99/100 | 295/300 |

All three initializations use the same 100 terminal game seeds. Counts are
controller/episode pairs, not300 different maps. Seed 81 joint was the development
pilot; the unchanged procedure was then frozen before its terminal evaluation
and before the seed 82/83 runs. All original terminal outcomes replay exactly.

Both acquisition arms meet the >=80/100 quality contract for every seed. The
stricter predeclared initial<=30/100 condition fails for seed 82 (33/100); it
passes for seeds 81 and 83. This condition is retained rather than revised.
Joint and interface-only acquisition both total 295/300, so discrete rebinding
has no aggregate success advantage here. Individual binding interventions
have different effects; see the complete diagnostic records.

![Acquisition trajectories](acquisition.png)

## Run it

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python code/construct.py check
.venv/bin/python code/play.py --arm joint --controller-seed 81 --game-seed 980000
```

Fresh acquisition uses only the included compiled bank and game feedback:

```sh
.venv/bin/python code/construct.py train --out fresh-run --seed 81 --arm joint
.venv/bin/python code/construct.py test --run fresh-run
.venv/bin/python code/verify.py --run fresh-run --out fresh-verification --interventions
```

Training seals the selected arrays before the separate terminal test. It refuses
to overwrite a run. The terminal command refuses to overwrite recorded outcomes.
The portable bank contains24 components and has the same numeric coefficients as
the original extracted bank. Source pretraining/extraction are inherited costs.

## What is acquired

Pixels -> fixed random projection -> acquired input transport -> four frozen
native scalar responses -> acquired shared interface -> fixed action decoder.

The joint arm additionally learns response/partial descriptions at its current
states, proposes discrete rebindings, transports the interface, and accepts or
rolls back using development feedback. Proposals are generated from source
measurements and task gradients, not supplied as hand-designed solutions.
The interface-only arm is also autonomous acquisition; its result measures the
additional role of rebinding. Full costs include rejected proposals and all
post-retention development attempts. See results.json, data/, verification/ and
the prospective protocol for complete outcomes, ledgers and interventions.

Checkpoint7 recovered previously trained behavior using pre-damage targets.
Checkpoint8 learns reliable behavior without that successful reference. Initial
controllers sometimes succeed, but none is described as incapable of every
successful action. The measured missing capability is reliable task execution.

## Provenance and established methods

The source is the published Qwen3-0.6B-derived component bank in Checkpoint05,
context0.6B-151003-integrated. NumPy PPO supplies continuous optimization; quadratic
response/partial fitting and affine transport supply component descriptions and
connections. The artifact records this implementation, not a claim that frozen
features or reinforcement learning were invented here.

PPO: https://arxiv.org/abs/1707.06347
PathNet: https://arxiv.org/abs/1701.08734
ViZDoom: https://arxiv.org/abs/1605.02097

The game engine and source model retain their upstream licenses. No game engine,
scenario WAD or full language-model checkpoint is bundled.

## Resource ledger

The complete retained raw arrays occupy **57,240 bytes**, including pixel
standardization, fixed visual/action arrays, source bank, acquired interfaces,
bindings and critic. This is not process memory or a complete language model.
Each original acquisition uses 655,360 requested game ticks plus 4,096 calibration
ticks; development, rejected candidates and terminal work are charged separately.
The Python acquisition process peaks at approximately 62-68 MiB, excluding the
separate game engine. A portable fresh acquisition reproduces all selected arrays,
eight binding-selection decisions and 200 terminal episode records exactly.
