# Checkpoint 8: first acquisition from a task contract

Prospective working protocol, recorded before the first acquisition run.
Scientific criteria and budgets below remain as originally recorded.

## One question

Can a runtime that has never been trained to play this task acquire successful
pixels-only control through executable arrangements and interfaces over a frozen
pretrained component bank, using game feedback without a competent teacher?

Checkpoint 7 is rehearsal-assisted reconstruction. This study does not load its
controllers, visual adapters, action readouts, rehearsal arrays or repair maps.
The only inherited numerical source is the published Checkpoint 5 component bank
from Qwen3-0.6B, context 151003. No source coefficient is updated.

## Task and permission boundary

ViZDoom Basic, single target, left/right/shoot. RGB block means are the only
policy observations. Game rewards/outcomes are the task contract and learning
feedback. Random-action observation calibration is allowed and charged. Target
locations, labels, scripted action rules, teacher outputs, demonstrations and
any previously successful game controller are excluded. The environment's action
set, preprocessing, optimizer and construction grammar are supplied, not learned.

An initial controller is constructed once per seed, before any task optimization.
Its initial source bindings use generic native derivative diversity, not task
performance. Its visual projection (576x9) and action decoder (4x3) are random,
then frozen. Its initial control performance is reported rather than selected to
be poor. This is operational missing capability, not an impossibility theorem.

## Acquired construction

Four native RMSNorm/SwiGLU scalar fragments are active. A learned 9x9 input
transport and 9-value shift drive the source fragments. A learned 4x4 shared
feature interface and 4-value shift connect to the fixed action decoder. Thus
110 continuous interface values and up to four discrete bindings are acquired.
A five-value critic is auxiliary acquisition state, not a teacher.

Continuous acquisition uses standard PPO through exact source partials. Every
20 updates, joint construction acquires quadratic response/partial profiles
over available components from its own current observations. It ranks rebindings
by task-gradient alignment and local readout curvature, transports the current
interface, and accepts a proposal only if development feedback improves. Own
current responses are allowed; there is no successful reference to reconstruct.

Do not present PPO, gradient optimization, quadratic fitting, or frozen-feature
learning in isolation as newly invented. The studied construction is the whole
requirement-to-executable loop, with the specific acquired object disclosed.

## Arms and primary criterion

1. No acquisition: exact initial arrangement, fixed for the full study.
2. Interface acquisition: continuous interfaces, original bindings retained.
3. Joint construction: identical continuous mechanism plus acquired-profile
   proposals, transport and feedback acceptance of discrete rebindings.

Initial pilot seed 81: 160 updates x 1,024 sampled action steps; learning rate
.003; six PPO epochs; minibatch 128; assess every 10 updates. Up to three
candidate development evaluations every 20 updates. All failed attempts and
rollbacks count. If engineering is revised, save the old run, label the revision
and use only development evidence to revise. Never use terminal outcomes for
algorithm selection.

The primary criterion is >=80 successes in 100 terminal episodes per acquired
controller and <=30/100 for its initial arrangement. Report each controller and
arm independently. One positive pilot is not replication. Upon successful
development engineering, freeze the implementation and run both acquisition arms
for independent initialization/action seeds 81,82,83. If seed81 was used in
engineering, describe its reuse explicitly. All use the same terminal game seeds,
so 300 controller/episode pairs do not mean 300 different maps.

Calibration seeds start 810000. Training starts 820000. Twenty development seeds
830000..830019. Terminal seeds 980000..980099 are used only by a separate process
after retained arrays and choices are sealed. Record all episode-level results.

## Verification and costs

Before running, check analytic interface gradients against centered finite
differences. Hash source coefficients, frozen random visual projection and fixed
action decoder before and after acquisition. Native bank/source formulas remain
as verified in Checkpoint7. Record every proposal, acquired profile, candidate,
acceptance, rollback, source response/partial query, interaction and cost.

Replay retained and initial controllers in a clean process. With no refitting,
revert acquired interfaces/bindings and blank pixels to diagnose dependence.
Separate initial calibration, continuous acquisition, topology screening,
development selection and terminal validation. Report wall time, Python RSS
(excludes the separate game engine), active cap, archive bytes, fixed random
interfaces, learned interface values and auxiliary critic. Charge all failures.

The meaningful result is first acquisition without a competent reference, not
evidence that the original language model knew Doom, that pretraining is
necessary, or that this task requires a larger model.
