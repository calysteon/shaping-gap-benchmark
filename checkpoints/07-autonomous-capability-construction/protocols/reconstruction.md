# Doom lesion-and-recovery pilot

Scientific protocol and frozen-protocol replication record.

## Question

Can a controller built with frozen pretrained neural fragments recover game-playing
performance after a development-selected lesion, using surviving fragments and an
acquired shared interface, with its visual adapter and action readout frozen?

## Scope and provenance

Use ViZDoom Basic (screen pixels; left, right, attack). Source neural fragments
are the released Qwen3-0.6B bank from Shaping Gap Checkpoint 05, context
0.6B-151003-integrated. This is a new game controller over that bank, not an
unchanged invocation of the earlier temporal controller. The visual adapter and
action/value readouts are trained for Doom. No language prompting or hosted API.

## Stages

1. Train an intact controller from game rewards. Original fragment weights frozen.
   Initial active count four, with a predeclared fallback to two or one if needed.
2. Capture source-history feature responses and partials before lesion. This cache
   is charged as retained rehearsal data and acquisition work, not free knowledge.
3. On development episodes only, choose the smallest subset of active fragments
   whose removal reduces kill rate at least 40 percentage points and to at most
   30%. If none satisfies this, report the criterion failure without using test
   episodes to choose another lesion.
4. Physically exclude lesioned fragment rows from the repair bank. Adapter and
   policy hashes must remain unchanged. Cached pre-lesion responses can be used;
   the removed components cannot be executed by damaged/repaired controllers.
   An isolated intact reference can still execute its original bank for comparison.
5. Acquire replacement configurations from surviving bank rows, bounded by the
   intact active-component count. Rank using cached response values and partials,
   fit one shared affine compatibility map, select using development episodes.
6. Compare intact, lesioned, interface-only repair, random replacement plus fitted
   interface, and value/partial-guided replacement plus fitted interface. Use the
   same saved source history and equal numbers of feedback episodes/candidates
   for the repair arms. Report unequal numerical screening work separately.
7. Seal all artifacts before held-out game episodes. Primary pilot test uses 100
   episodes per arm, identical seeds. Report kill rate, mean return, time, shots,
   recovery fraction and paired differences. Save every episode, not highlights.

## Success conditions

Intact development kill rate >=80%. Valid lesion as above. Primary recovery:
guided repair recovers >=75% of lost kill rate on held-out episodes and strictly
outperforms the lesioned controller. This is a single-controller engineering
pilot; generalization across independently trained controllers requires follow-up.
Guided superiority over random or interface-only is a separate measured question.
Keep any unsuccessful stages and revisions explicitly recorded.

## Accounting and integrity

Count training and repair game frames, episodes, selected/native fragment calls,
partial queries, wall time, process RSS, compressed artifacts and raw array bytes.
The original substrate, surviving archive, rehearsal memory and executable
controller are separate storage categories. Do not describe runtime payload as
whole-process RAM. Record seed ranges, dependency versions and source hashes.
Training/development seeds and terminal test seeds are disjoint. Final test
results must not be used to select a controller in this pilot.

## Frozen-protocol replication

After the first held-out run, repeat unchanged training and repair for controller
initialization/action-sampling seeds 72 and 73 (initial run 71), with the same
development and held-out game-seed sets. No hyperparameter or selection change.
These test new trained controllers on the same unseen-to-training episode set;
they are not three independently designed experiments or three independent maps.

## Schedule

Environment and controller first; establish intact competence before claiming a
lesion/recovery result. All timings and achieved results replace estimates.
