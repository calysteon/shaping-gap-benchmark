# Checkpoint 10: deployable adaptation from task experience

The harness is implemented, packaged and exercised with two task/learner pairs.
It collects experience, acquires changes, tests candidate deployments against
development/protection contracts, retains accepted states, saves optimizer/RNG
state and continues into further sessions. Terminal evaluation is separate and
read-only. All original source coefficients remain fixed.

![Experience versus held-out performance](harness-progress.png)

## Constructor runtime

The runtime begins with inherited single-relation operations, with no acquired
response-correction law or higher program. After twelve work jobs it acquires
the response interface. After a further twelve jobs it acquires a higher
multimode constructor that calls the retained interface. Its retained snapshots
score **0/60 -> 26/60 -> 60/60 -> 60/60 -> 60/60** on a seed panel opened only
after all four blocks were sealed. Calibration and retention-gate jobs are
additional charged work, not included in those work-job counts.

The session is actually stopped after the first acquisition and resumed in a
new process before the higher acquisition. The functional test suite separately
compares uninterrupted and resumed runs bit exactly, including counters and
learned construction IDs. The included continuation utility starts another
session from the worker, retained construction, RNG and experience cursor while
preserving the original session and using fresh terminal seeds. That continuation
scores 60/60 -> 60/60: retained competence with an observed plateau, rather than
an assumed further gain.

The 0/26/60 panel was also seen in the development pilot; its repeat in the
resumed run is not an independent validation. After the primary deployment was
frozen, a separately fixed panel of 60 new seeds scored
**0/60 -> 32/60 -> 60/60 -> 60/60 -> 60/60**.
That panel never entered adaptation, gate decisions or method selection.

This is the acquired-construction method inside a running task loop. The
constructor acquires from observed matrices and the declared joint requirements;
it never receives latent-angle labels or oracle target matrices. The task
environment uses the oracle only to assess submitted solutions. The source
context topology, typed operator language, optimizers, sensing and mathematical
certificates are supplied. The acquired law and consolidated program are stored
explicitly in the runtime state. Numerical acceleration identities remain
established building blocks.

## Episodic controller runtime

The same harness runs a pixels-only ViZDoom Basic adapter with the inherited
frozen-component controller learner. All six adaptation runs (three seeds,
joint and fixed-binding interface arms) finish and seal before any primary
terminal outcomes are opened. Each snapshot is tested on the same 100 terminal
seeds; selection and protection use disjoint development panels.

| Initialization | Initial | Final joint | Change | Rebindings accepted / proposed |
|---|---:|---:|---:|---:|
| 111 | 45/100 | 87/100 | +42 | 4/12 |
| 112 | 31/100 | 89/100 | +58 | 0/12 |
| 113 | 32/100 | 100/100 | +68 | 1/12 |

The joint arm improves **108/300 -> 276/300** controller/episode
pairs. Every controller exceeds 80/100 final successes and improves by at least
30 successes. The interface-only control improves from the identical aggregate
initial score to **269/300**. Joint rebinding has seven additional final
successes at this horizon, with additional development cost; no broad
reorganization-specific superiority is inferred from three initializations.

All earlier-stage scores are included. Fixed-binding seed 113 reaches 100/100
at an earlier stage and finishes at 98/100. Development/protection gates therefore
provide measured regression control on their own panels, not a guarantee of
monotonic fresh performance. The retained actor and exploratory work actor are
distinct; rejected retention candidates leave deployment unchanged while the
work actor continues learning.

The scenario is single-target Doom Basic, not the full game. Interface training
uses established NumPy PPO, with response/partial fitting and affine transport
for rebinding. The harness integrates their lifecycle; it does not claim their
invention, general language improvement or pretraining-specific necessity.

## Deployment and continuation

Install the included wheel or the source project. NumPy is sufficient for
constructor jobs; ViZDoom is optional for the game adapter. The wheel was unpacked
and run from an unrelated working directory with no original workspace imports:
acquisition, terminal evaluation and full-episode replay pass from packaged code
and assets alone.

```sh
shaping-harness run --task operators --out my-runtime --stop-after 1
shaping-harness resume --run my-runtime
shaping-harness evaluate --run my-runtime
shaping-harness play --run my-runtime --episodes 10
shaping-harness-continue --from my-runtime --out next-runtime --additional-updates 20
```

`run` performs task experience and adaptation; `play` executes the retained
construction without learning. A new task supplies an importable adapter and a
compatible learner. The numeric/discrete controller and matrix-action constructor
demonstrate distinct learner types behind the same lifecycle. Arbitrary-task
success is not a property of the adapter API itself.

## Resource accounting

The active controller executes four frozen fragments from a fixed inventory.
One deployed controller has 57,240 raw bytes across its source, fixed
observation/action arrays, acquired interfaces, critic and binding IDs. Training
also holds optimizer arrays. Worker plus retained actor hold approximately
112,824 raw array bytes with the shared source bank counted once, before
rollouts, proposal candidates, profile fits, Python overhead and the external
game engine. These array counts are not whole-process RSS measurements.

The controller rollout is bounded by the requested batch plus the declared
maximum episode length. Complete-episode batches slightly overshoot the nominal
1024-step target; actual steps/ticks are logged. The constructor learner keeps
at most 32 observed examples, then clears them after consolidation. Archived
snapshots and logs grow on disk and are distinct from bounded active state.

The full ledger includes random-action calibration, exploratory task actions,
PPO/interface updates, all candidate profiles, rejected proposal evaluations,
selection/protection, terminal panels and final replay. The joint arm uses
2,187,532 requested game ticks through all
adaptation/development phases, versus 2,099,240
for fixed-binding interfaces; these arms are not matched total-cost comparisons.
The source component inventory and random projection/decoder remain unchanged.

Task `ticks` are declared units: requested game ticks for Doom, and source gate
evaluations per submitted operator job for the constructor adapter. The current
calibration loop initializes one unused next episode when its final action
terminates. Its setup lies in measured wall time; for the operator adapter this
is one additional 48-gate source preparation beyond submitted-job tick totals.
The explicit cost ledger applies that correction. Overall startup/IO are present
in experiment wall time; per-phase wall totals are descriptive timings, not a
controlled speed benchmark. Original full-model preparation, whole-process and
game-engine peak memory, and energy are separate measurement gaps.

## Verification

- Eight functional checks pass, covering exact resume for both learner types,
  refusal of terminal evaluation before sealing, read-only evaluation, bounded
  constructor experience, task mismatch/corrupted-state rejection and actual
  rollback of a selection-overfit candidate that violates protected behavior.
- All 600 final Doom episode records replay exactly, including greedy actions,
  observation hashes, rewards and terminal outcomes.
- All 60 primary and 60 continuation constructor jobs replay exactly.
- Every frozen source/fixed-array signature and archived deployment hash passes.
- Every gate decision is checked; rejected candidates preserve deployment.
- The wheel includes the source banks and inherited rules, excludes experiment
  logs/private lab notes, and executes without workspace dependencies.

Individual state files are written atomically with a final integrity manifest.
Incomplete multi-file saves are detected and refused. Automatic recovery from
every possible mid-write interruption is beyond this first version; update-
boundary resume is the behavior demonstrated here.

## What this establishes

Checkpoint 09 demonstrated reusable constructor transfer. This harness provides
the operational lifecycle: **task experience -> acquired change -> regression
gate -> retained runtime -> further experience**. Its constructor example shows
an acquired interface feeding the acquisition of a higher program during that
loop. Its control example shows retained task improvement from direct interaction
without changing the source coefficients.

Further gains remain empirical. The continuation already shows a plateau after
the supplied task family is solved. The next research questions are richer task
adapters, repeated acquisitions that address new unmet requirements, and full
lifecycle economics on longer streams. This release is an inspectable foundation
for those experiments, not a guarantee that every deployment continually improves.
