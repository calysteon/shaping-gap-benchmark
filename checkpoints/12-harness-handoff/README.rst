Shaping Gap Benchmark XII · Harness-to-Adapter Transfer
=======================================================

**Result.** A trace-trained adapter matched 16 of 16 plans on the balanced
Ergo challenge. The sealed rules then matched 24 of 24 builds on new supplied
graphs. A direct trace lookup tied both results. Six paired builds exposed
missing inputs that prevented correct predictions.
`Assessment, prior work and reproducible audit <ASSESSMENT.rst>`_

A release operator needs to know which jobs will run before authorizing an
incremental build. In this case study the plan covers two header generators,
two compiles and the release target. An incorrect plan can miss downstream work
or reserve a build window that is unnecessary. The environment uses actual
Ninja manifests, warm build logs, recorded GCC depfiles, order-only edges and
``restat``. The worker commands stand in for a generator, compiler and linker.
Every expected job comes from Ninja executing the changed build in a disposable
workspace. The model sees the rules and observations available before the
build. `Ninja manual <https://ninja-build.org/manual.html>`_

The task is specific to this build setup. A spec revision can run the generator
while leaving the ABI unchanged, allowing Ninja to clear downstream work if
the output timestamp is preserved. A header can be required for ordering
and can also be a tracked dependency through the previous compile's depfile.
A missing release receipt brings in a separate reason for the final job to
run. A complete answer has to account for all five jobs at once.

The harness supplies traces during acquisition. It can also reconcile any
proposed plan by running the build. That mode charges one Ninja invocation per
incremental decision and uses the authoritative execution trace as a ceiling.
The Ergo arms use the captured states of the original checkpoint and its
Yes/No output rows. The direct-field control applies the same rules to the
typed observations.

First pass using final job feedback
-----------------------------------

The first 32 environments supply feedback for the four upstream jobs. A single
learned interface reads the original model's final residual at each queried job
and writes a correction before the original vocabulary readout. The same
coefficients are used for both generators and both compiles. The frozen
checkpoint supplies the residual states and output rows. The intervention can
also be understood as a learned answer readout.

The next 24 environments introduce more joint changes. The retained reader is
reused in a new assembly that feeds the two compiled-job responses to a learned
release decision. That decision also receives the observed receipt state and
the model's original release margin. The build graph supplies which jobs feed
the release target. The effect of those jobs on the release decision is fit
from traces. The release fit also uses the first 32 release outcomes, withheld
until this phase, and out-of-fold upstream responses for those cases.

A separate 32-environment set has fresh job names and held-out combinations on
the same graph topology. The adapter is sealed before the terminal outcomes
are opened. The terminal controls compare native Ergo, acquisition without a
release composer, a composer fed by original Ergo responses, direct release
training from the release residual, shuffled feedback and token features
without Ergo. One intervention disables the acquired parent responses while
holding the trained composer fixed. Upstream decisions remain fixed during
this intervention.

The study tests whether the harness can hand off one job to a retained
model-derived interface, and whether that interface adds value when reused for
another job. The case uses a controlled environment, a binary decision at each
job, an explicitly supplied graph and a small learned adapter.

Second pass using intermediate events
-------------------------------------

Ninja's job trace alone merges two different events. A job can run and leave
its output untouched. In the second pass the harness records both the job names
and the timestamps of the two generated headers. It also supplies the observed
input facts in typed fields in Ergo's context. The acquisition process learns
one common reader from the frozen residual states for those fields. It searches
Boolean expressions in increasing gate count against the harness's event
feedback for three interfaces. Those interfaces predict whether a generator
runs, whether it writes a header and whether the corresponding compile runs.
The same three constructions run on both branches. The context format, graph
edges and candidate Boolean gates are supplied.

Release acquisition receives separate feedback. It can compose only gates
that were retained by an upstream construction. At deployment each intermediate
result is written into the native residual at its queried job, read through
Ergo's original Yes/No token rows and passed to its consumer. The held-out
scenarios use fresh module names and unseen pairs of branch configurations
on the supplied two-branch graph. The control that bypasses Ergo's states
and reads the typed input fields directly runs the same learned constructions.
This exposes how much of the result the acquired logic can explain by itself.

The first pass recovered 2 of 32 complete plans, the same as bare Ergo. The
intermediate-event pass recovered 20 of 32, compared with 0 for bare Ergo on
that case set. The direct-field control recovered 32 of 32. The adapter
misread 49 of 352 typed input facts, which identified the reader as a place
to improve. The second set also had 31 release jobs in 32 cases. A model that
always chose to link would score 31 there. A separate balanced challenge
therefore checks a revised reader with the acquired rules fixed.

The revised reader is trained on the original acquisition inputs and tuned
against observed fields in the original growth set. This stage uses fact
labels from the supplied inputs. The canonical event constructions were
selected from Ninja's feedback in the earlier acquisition and growth stages.
The balanced challenge uses new builds and provides no feedback to either
stage of acquisition.

Balanced challenge results
--------------------------

The sealed deployment recovered all 16 complete plans without running Ninja.
Eight scenarios required a release job and eight did not. The revised reader
decoded all 176 environment fields. Substituting native Ergo's compile responses
while keeping the learned release construction fixed changed seven release
decisions, and all seven changes were errors.

.. list-table:: Held-out challenge
   :header-rows: 1
   :widths: 52 16 16 16

   * - Configuration
     - Complete plans
     - Release decisions
     - Ninja calls
   * - Bare Ergo
     - 0/16
     - 8/16
     - 0
   * - Retained upstream constructions
     - 8/16
     - 8/16
     - 0
   * - Upstream constructions and acquired release rule
     - 16/16
     - 16/16
     - 0
   * - Acquired release rule fed native compile responses
     - 9/16
     - 9/16
     - 0
   * - Acquired constructions fed typed fields directly
     - 16/16
     - 16/16
     - 0
   * - Ninja-assisted plan
     - 16/16
     - 16/16
     - 16

In ``challenge-14`` both header generators ran. The ``snapshot`` header
changed and was absent from the recorded depfile. The revision-only ``lookup``
spec update preserved its header timestamp. Neither compile nor the release job
ran. The full construction recovered that exact plan. The direct-field control
shows that the acquired rules alone explain scheduling success given the typed
facts. Ergo supplies a learned reader for those fields and a native execution
interface for the acquired rules. The case establishes capability in the
composed system over this graph and task family.
`Run summaries <data/EVIDENCE.json>`_ · `Reproduction protocol <data/PLAN.json>`_

Reproduce
---------

First verify the included records and reconstruct the sealed rules. This step
uses Python and NumPy and runs without Ergo or Ninja. With Ninja installed,
the second command runs the topology and paired-case audit again using the
archived acquisition traces.

.. code-block:: sh

   checkpoint=checkpoints/12-harness-handoff
   python -m pip install -r "$checkpoint/requirements.txt"
   python "$checkpoint/verify.py"
   mkdir -p runs
   python "$checkpoint/audit.py" --source "$checkpoint/data/intermediate" \
       --challenge "$checkpoint/data/balanced" --ninja /path/to/ninja \
       --out runs/checkpoint-12-audit

To repeat the original final-feedback run, use Python with MLX, NumPy
and tokenizers, an installed Ninja executable, a local ``ergo_code`` runtime,
and the original Amazon Ergo MXFP4 checkpoint. Install
``requirements-native.txt`` into the runtime's Python environment. Run from
the repository root and choose a fresh directory under ``runs/``.

.. code-block:: sh

   work=runs/ergo-ninja-case
   mkdir -p "$work"
   python checkpoints/12-harness-handoff/study.py prepare --out "$work" --ninja /path/to/ninja
   python checkpoints/12-harness-handoff/study.py capture --out "$work"
   python checkpoints/12-harness-handoff/study.py shape --out "$work"
   python checkpoints/12-harness-handoff/study.py evaluate --out "$work"

``capture`` accepts explicit ``--model`` and ``--runtime`` paths. The runtime
path is the directory containing the ``ergo_code`` Python package and can be
omitted when that package is installed in the selected environment. The
archive contains synthetic fixtures, normalized manifests, actual job logs,
recorded decisions and seals. It relies on separately installed tools and
weights for a native reproduction. Recorded capture timings and digests are
in the run summaries. `Amazon Ergo terms <../11-prime-folds/assets/AMAZON-ERGO-LICENSE.md>`_
``prepare`` saves the actual manifests and before-and-after Ninja logs.
``capture`` writes the checkpoint fingerprint and original scores.
``shape`` fits and seals the adapter. ``evaluate`` saves predictions before
reading the terminal execution traces.

To run the intermediate-event study, use a separate run directory and add
``--typed`` to all four commands.

For the balanced challenge, start another fresh directory and pass
``--typed --challenge`` to ``prepare``. Then use ``capture --typed``,
``shape --typed --source <intermediate-event-run-directory>``, and
``evaluate --typed`` with the challenge directory as ``--out``.
