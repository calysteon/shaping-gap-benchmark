# Shaping Gap Benchmark X: Task Adaptation Harness

**Deploy a compatible learner into a task, acquire changes from experience,
retain validated improvements, and continue from the saved runtime.**

The harness makes the lifecycle executable. A task adapter supplies observations,
actions, feedback and episode boundaries. A learner supplies the acquisition
method. The harness collects bounded experience, evaluates proposed changes,
protects the retained deployment, saves learning state and records costs. Fresh
evaluation is a separate command that opens sealed snapshots without learning.

Two included learners exercise the same API:

- **Constructor learner:** acquires a response interface and then a higher
  correction program from successive interfering-source tasks. This brings the
  acquired-construction mechanism into an adaptive task runtime.
- **Frozen-component controller:** learns task interfaces with PPO and acquires
  response/partial profiles for component rebinding. A pixels-only Doom adapter
  demonstrates episodic control. The pretrained fragment coefficients stay fixed;
  interface learning is training and is charged.

The included methods reuse established numerical and reinforcement-learning
building blocks. This checkpoint's work is the deployable task/learner boundary,
retained acquisition lifecycle, regression gate, persistence and inspectable
evaluation. A new task needs an adapter and a learner compatible with its
observations, actions and requirements.

## Try the acquisition loop

From this directory:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m shaping_harness run --task operators --out my-runtime --stop-after 1
.venv/bin/python -m shaping_harness status --run my-runtime
.venv/bin/python -m shaping_harness resume --run my-runtime
.venv/bin/python -m shaping_harness evaluate --run my-runtime
.venv/bin/python -m shaping_harness verify --run my-runtime
```

The constructor starts with Checkpoint 09's inherited single-relation rules.
It initially attempts one-pass composition. Each experience block can acquire
one construction transaction: first a scalar response interface, then a higher
program using that interface across multiple response modes. The active learner
keeps at most 32 example observations, and clears them after consolidation.
It does not start with the completed correction law.

The default example runs four blocks of twelve task jobs. It saves after each
block. The `--stop-after 1` command demonstrates a real pause/resume between
interface acquisition and higher-program acquisition. Terminal evaluation uses
60 distinct seeds unavailable to retention and learning; it is opened after the
adaptation seal exists. Every retained snapshot is evaluated, so plateaus and
regressions remain visible.

`play` performs read-only deployment on new task inputs:

```sh
.venv/bin/python -m shaping_harness play --run my-runtime --episodes 10
```

To continue doing the task and learning beyond a completed phase:

```sh
.venv/bin/shaping-harness-continue --from my-runtime --out my-next-session --additional-updates 20
.venv/bin/python -m shaping_harness evaluate --run my-next-session
```

Continuation carries the exploratory worker, retained deployment, optimizer
where applicable, RNG, experience cursor, source signatures and cost history.
The preceding session remains unchanged, and the new phase gets a disjoint
terminal seed window. Improvement is measured at each phase rather than assumed.

## Episodic control

Install the optional game dependency, then run the same lifecycle:

```sh
.venv/bin/python -m pip install -e '.[doom]'
.venv/bin/python -m shaping_harness run --task doom --out my-doom-runtime --seed 111
.venv/bin/python -m shaping_harness evaluate --run my-doom-runtime
.venv/bin/python -m shaping_harness play --run my-doom-runtime --visible --episodes 3
```

This is ViZDoom Basic, a single-target scenario. The learner receives pixel
observations and game reward. It learns 110 interface values plus five critic
values around four active source fragments, with the observation projection
and action decoder fixed. The `joint` arm also profiles available component
responses/partials, ranks rebindings and transports interfaces. `--arm interface`
holds bindings fixed and is included as a strong control.

The learner is inherited from the public Checkpoint 08 kernel. Its source and
changes are recorded in `KERNEL-PROVENANCE.json`. The constructor learner reuses
the separately documented acquired-response construction work. This harness
does not make an arbitrary task solvable merely by attaching a task name.

## Attach a task

```python
import numpy as np
from shaping_harness import TaskSpec, Step

class MyTask:
    spec = TaskSpec(
        name="my-control-task",
        observation_size=3,
        actions=("left", "hold", "right"),
        max_episode_steps=100,
        reward_scale=1.0,
    )

    def reset(self, seed):
        # Initialize your environment deterministically for evaluation/replay.
        return np.zeros(3)

    def step(self, action):
        # Perform the action and return actual task feedback.
        return Step(observation=np.zeros(3), reward=0.0,
                    terminated=False, success=False)

    def close(self):
        pass
```

Save your adapter in an importable module and run:

```sh
.venv/bin/python -m shaping_harness run --task my_module:MyTask --out my-task-runtime
```

The default frozen-component learner handles numeric observation vectors and
discrete actions. The adapter sets a meaningful reward and terminal success
condition. `LineReachTask` is a complete small control adapter for development
and API tests. The operator adapter instead submits matrix-valued actions and
uses a constructor learner:

```sh
.venv/bin/python -m shaping_harness run --task operators --learner shaping_harness.operator_learner:InterferenceLearner --out operator-runtime
```

Other learners implement the lifecycle protocol in `shaping_harness/api.py`:
initialization, action selection, experience update, construction proposals,
snapshot/clone, immutable signature, counters and bounded-state reporting.
Persistence resumes the declared learner type; the core does not import its
specific optimization algorithm.

## What is retained

The exploratory worker performs the task and learns from its own experience.
The retained deployment changes only after a selection improvement and a
protection check. Rejected candidates leave the deployed construction unchanged;
the work actor can continue investigating. The protection floor tracks the best
observed protection success count, with the declared allowance, rather than
silently allowing repeated degradation against a moving lower baseline.

Selection and protection are development feedback. They are not untouched
validation. The gate provides measured regression control on those inputs;
fresh performance can plateau or regress and is reported. All experience used
to learn or retain, including rejected proposals, is charged.

Rollouts end on an episode boundary. Saved state includes optimizer, RNG and
the next episode seed, so resume does not rely on an unrecorded game frame.
Files are individually written atomically and have a manifest committed last.
An incomplete or altered state is detected and refused; this first version
does not automatically recover every possible mid-write process failure.

## Artifacts and budgets

- `current/`: worker, retained policy, optimizer/RNG/session state and integrity manifest.
- `snapshots/`: archived retained deployments for progress evaluation.
- `events/`: all proposal/profile and retention decisions, including failures.
- `progress.jsonl` and `work-episodes.jsonl`: experience and resource history.
- `adaptation-seal.json`: source, policy and snapshot hashes before terminal evaluation.
- `terminal.json`: every initial/retained result on the held-out seed panel.
- `VERIFICATION.json`: frozen-array, gate, snapshot and full-episode replay checks.

The frozen-component learner holds four active slots. Experience is capped at
one batch plus the adapter's maximum episode length. The constructor learner
keeps at most 32 examples and two inherited projection operations. Raw retained
arrays/serialized state are reported separately from optimizer memory, working
buffers, process RSS and archived logs. The history archive grows on disk; it is
not part of the bounded active learner state.

Source arrays are compact transformed components from the pinned public Qwen3
checkpoints, not complete models. Source extraction/pretraining are inherited
costs. This runtime performs no hosted model calls and no underlying source
weight updates. Optional game execution uses the installed ViZDoom package.

## Validation

`PLAN.json` fixes the primary streams before adaptation. `experiment.py` runs
three controller initializations in joint and interface-only arms, seals all
adaptation runs, and only then opens terminal evaluation. `selftests.py` checks
exact update-boundary resume for both learners, evaluation isolation, source
integrity checks, bounded constructor experience and actual rejection of a
selection-overfit candidate that damages protected behavior.

The complete numerical outcomes and costs are in `RESULTS.md`. The release
includes all six game runs, both acquisition arms, constructor acquisition and
continuation results, and verification receipts. Earlier repository checkpoints
retain their original paths and scope.

To unpack the recorded runs from a source release:

```sh
python3 -m zipfile -e data/evidence.zip .
```

For a complete new game validation (all six adaptations finish before testing):

```sh
.venv/bin/python experiment.py --out fresh-validation
```
