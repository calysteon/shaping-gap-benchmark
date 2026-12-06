Shaping Gap Benchmark
=====================

Checkpoint 12 · Harness-to-Adapter Transfer
-------------------------------------------

A Ninja harness teaches intermediate build decisions to an adapter over
frozen Ergo. The adapter reuses its acquired compile decisions for a separate
release decision and matches all 16 balanced plans. A follow-up audit finds
24 exact plans on new supplied graphs, a trace lookup that ties the result,
and six failures when recipe or object state is absent from the interface.

`Checkpoint guide <checkpoints/12-harness-handoff/README.rst>`_
· `Assessment <checkpoints/12-harness-handoff/ASSESSMENT.rst>`_
· `Audit records <checkpoints/12-harness-handoff/data/AUDIT.json>`_

Checkpoint 11 · Prime Folds
---------------------------

A prime fold is a primitive execution cycle bound to a frozen circuit, a
starting phase and a verified task contract. The checkpoint searches cycles
through period 18, seals the retained schedules before terminal replay and
serves promoted folds over a local JSON Lines interface.

`Prime Folds guide <checkpoints/11-prime-folds/README.md>`_
· `Measured results <checkpoints/11-prime-folds/RESULTS.md>`_

Task adaptation over frozen computation
-----------------------------------------

**Attach a task and let the runtime acquire and retain improvements from
experience, with the original source coefficients fixed.**

Checkpoint 10 is a deployable harness. Task adapters supply observations,
actions and feedback; compatible learners acquire interfaces or constructions.
The harness manages experience, regression checks, retained deployment,
save/resume, continuation and resource accounting.

`Use the harness <checkpoints/10-task-adaptation-harness/README.md>`_
· `See the results <checkpoints/10-task-adaptation-harness/RESULTS.md>`_
· `Install the wheel <checkpoints/10-task-adaptation-harness/dist/shaping_gap_harness-0.1.0-py3-none-any.whl>`_

Nathaniel Oh · Checkpoint 10

.. image:: checkpoints/10-task-adaptation-harness/harness-progress.png
   :alt: Constructor acquisition improves new-input success in two stages; three Doom controllers improve with experience, with the fixed-binding control shown
   :width: 100%

What it demonstrates
----------------------

The constructor runtime acquires a response interface, saves its state, resumes
in another process and acquires a higher program that uses the interface.
Retained snapshots score **0/60 -> 32/60 -> 60/60** on a new input panel.

In pixels-only Doom Basic, three controller initializations improve from
**108/300 to 276/300** successes on 100 shared test episodes per initialization.
The fixed-binding interface control reaches **269/300**. All three joint-arm
controllers meet the declared reliability and improvement criteria. Source
coefficients remain unchanged; task interfaces and executable arrangements learn.

Save/resume is tested exactly for both learner types. Rejected candidates preserve
deployment, and all final game episodes replay. Calibration, rejected proposals,
development checks and evaluation are charged. Full curves include plateaus and
fresh-score regressions; continued improvement is measured rather than assumed.

Run it
--------

From the repository root::

    python3 -m venv .venv
    .venv/bin/python -m pip install -e checkpoints/10-task-adaptation-harness
    .venv/bin/shaping-harness run --task operators --out my-runtime --stop-after 1
    .venv/bin/shaping-harness resume --run my-runtime
    .venv/bin/shaping-harness evaluate --run my-runtime

For further experience while preserving the preceding session::

    .venv/bin/shaping-harness-continue --from my-runtime --out next-runtime --additional-updates 20

The `guide <checkpoints/10-task-adaptation-harness/README.md>`_ covers custom task
adapters, pluggable learners, optional Doom execution, state budgets and full
reproduction. The `evidence archive <checkpoints/10-task-adaptation-harness/data/evidence.zip>`_
contains all recorded runs. Included methods reuse established reinforcement
learning and numerical construction tools; this checkpoint makes their task
adaptation lifecycle executable and inspectable.

Research direction
--------------------

The work develops capability through acquired organization of existing
computation. Checkpoint 09 demonstrated reusable constructor transfer.
Checkpoint 10 brings acquisition, retention and reuse into a task runtime that
can continue from experience. Longer streams can now measure cumulative gain,
maintenance, regression and acquisition cost with the same harness.

**Published foundation:**
`Dynamic Shaping: Acquiring Interfaces and Constructing Execution over Frozen Pretrained Components <https://arxiv.org/abs/2611.20573>`_
by Nathaniel Oh. Earlier papers, code and evidence retain their original paths.

Research checkpoints
--------------------

Each published checkpoint preserves its code, protocols, evidence and associated
paper or software artifact in a publication commit. Earlier papers and evidence
retain their original paths.
Follow the `commit history <https://github.com/calysteon/shaping-gap-benchmark/commits/main/>`_
and `machine-readable index <CHECKPOINTS.json>`_ to track the buildup.

.. list-table:: Published research checkpoints
   :header-rows: 1
   :widths: 10 40 30 20

   * - Checkpoint
     - Advance
     - Paper and evidence
     - Publication record
   * - **12 · Harness handoff**
     - Acquired build decisions feed a new release decision. Graph transfer,
       trace-lookup parity and missing-state counterexamples are documented.
     - `Guide <checkpoints/12-harness-handoff/README.rst>`_
       · `Assessment <checkpoints/12-harness-handoff/ASSESSMENT.rst>`_
     - December 5, 2026 · `Checkpoint commits <https://github.com/calysteon/shaping-gap-benchmark/commits/main/checkpoints/12-harness-handoff>`_
   * - **11 · Prime Folds**
     - Primitive schedule search, phase-aware verification and local deployment.
     - `Guide <checkpoints/11-prime-folds/README.md>`_
       · `Results <checkpoints/11-prime-folds/RESULTS.md>`_
     - December 5, 2026 · `Checkpoint commits <https://github.com/calysteon/shaping-gap-benchmark/commits/main/checkpoints/11-prime-folds>`_
   * - **10 · Task adaptation**
     - Deployable task adaptation: acquire changes from experience, retain
       validated execution, save/resume and continue across sessions.
     - `Harness and API <checkpoints/10-task-adaptation-harness/README.md>`_
       · `Results and costs <checkpoints/10-task-adaptation-harness/RESULTS.md>`_
     - November 27, 2026 · `Checkpoint commits <https://github.com/calysteon/shaping-gap-benchmark/commits/main/checkpoints/10-task-adaptation-harness>`_
   * - **09 · Constructor transfer**
     - Certified construction programs transfer across source bindings, port
       dimensions and supplied quantum task topologies; attributable reuse.
     - `Paper IX <checkpoints/09-reusable-construction/paper/shaping-gap-benchmark-ix.pdf>`_
       · `Code, data and reproduction <checkpoints/09-reusable-construction/README.md>`_
     - November 22, 2026 · `Checkpoint commits <https://github.com/calysteon/shaping-gap-benchmark/commits/main/checkpoints/09-reusable-construction>`_
   * - **08 · First acquisition**
     - First task acquisition without a successful reference; fixed source
       coefficients and visual/action arrays, acquired interfaces and bindings.
     - `Paper VIII <checkpoints/08-contract-driven-capability-construction/paper/shaping-gap-benchmark-viii.pdf>`_
       · `Code, data and reproduction <checkpoints/08-contract-driven-capability-construction/README.md>`_
     - November 15, 2026 · `Checkpoint commits <https://github.com/calysteon/shaping-gap-benchmark/commits/main/checkpoints/08-contract-driven-capability-construction>`_
   * - **07 · Reconstruction**
     - Autonomous reconstruction after component removal, with fixed trained
       consumers, four active fragments, fresh behavior and full controls.
     - `Paper VII <checkpoints/07-autonomous-capability-construction/paper/shaping-gap-benchmark-vii.pdf>`_
       · `Code, data and reproduction <checkpoints/07-autonomous-capability-construction/README.rst>`_
     - November 15, 2026 · `Checkpoint commits <https://github.com/calysteon/shaping-gap-benchmark/commits/main/checkpoints/07-autonomous-capability-construction>`_
   * - **06 · Further acquisition**
     - A second retained neural gain with shared program-contract compatibility;
       bounded recruitment, complete controls and a real application boundary.
     - `Paper VI <checkpoints/06-cumulative-contract-interfaces/paper/shaping-gap-benchmark-vi.pdf>`_
       · `Code, data and reproduction <checkpoints/06-cumulative-contract-interfaces/README.rst>`_
     - November 13, 2026 · `Checkpoint commits <https://github.com/calysteon/shaping-gap-benchmark/commits/main/checkpoints/06-cumulative-contract-interfaces>`_
   * - **05 · Component learning**
     - Learned component execution completes an acquired execution/interface reuse
       cycle without the original transformer graph; full controls and costs.
     - `Paper V <checkpoints/05-component-learning-cycle/paper/shaping-gap-benchmark-v.pdf>`_
       · `Code, data and reproduction <checkpoints/05-component-learning-cycle/README.rst>`_
     - November 13, 2026 · `Checkpoint commits <https://github.com/calysteon/shaping-gap-benchmark/commits/main/checkpoints/05-component-learning-cycle>`_
   * - **04 · Experience and reuse**
     - Experience acquires a retained execution/interface pair; two fresh-stream
       joint successes, positive pooled quality and 140/141 old instances retained.
     - `Paper IV <checkpoints/04-experience-acquired-reuse/paper/shaping-gap-benchmark-iv.pdf>`_
       · `Code, data and reproduction <checkpoints/04-experience-acquired-reuse/README.rst>`_
     - November 13, 2026 · `Checkpoint commits <https://github.com/calysteon/shaping-gap-benchmark/commits/main/checkpoints/04-experience-acquired-reuse>`_
   * - **03 · Execution and compatibility**
     - Preserved neural augmentation and shared observation interfaces establish
       the execution/compatibility mechanism over two frozen model sizes.
     - `Paper III <checkpoints/03-preserved-neural-augmentation/paper/shaping-gap-benchmark-iii.pdf>`_
       · `Code, data and reproduction <checkpoints/03-preserved-neural-augmentation/README.rst>`_
     - November 13, 2026 · `17822c9 <https://github.com/calysteon/shaping-gap-benchmark/commit/17822c9fab3291c91fe476d0a04bf869c0244e15>`_
   * - **02 · Scaling and functions**
     - Response-moment evaluation scales from 22 to 512 components;
       fixed programs implement complete finite Boolean functions.
     - `Paper II <checkpoints/02-scaling-and-functions/paper/shaping-gap-benchmark-ii.pdf>`_
       · `Code, data and reproduction <checkpoints/02-scaling-and-functions/README.rst>`_
     - November 12, 2026 · `f558ee9 <https://github.com/calysteon/shaping-gap-benchmark/commit/f558ee9f3cda6c2fdc734d9d5ecd8ee3b6cd63d9>`_
   * - **01 · Foundation**
     - Effect interfaces, incoming-context sensitivity and compatibility-guided
       execution of original frozen neural components.
     - `Paper I <paper/shaping-gap-benchmark.pdf>`_
       · `Original artifact guide <checkpoints/01-effect-interfaces/README.rst>`_
     - November 12, 2026 · `20b5a2a <https://github.com/calysteon/shaping-gap-benchmark/commit/20b5a2a8d63998b13e78041d0d3b7ec7812779e7>`_

Authors and citation
--------------------

Checkpoints 10 through 12: Nathaniel Oh. Earlier checkpoint papers retain their
original author lists. Cite the checkpoint used, including the repository
revision for the `Checkpoint 12 case study <checkpoints/12-harness-handoff/CITATION.cff>`_.
The published Dynamic Shaping paper is `arXiv:2611.20573 <https://arxiv.org/abs/2611.20573>`_.
`CITATION.cff <CITATION.cff>`_ retains that paper's preferred citation.
Model provenance and licensing are in
`THIRD_PARTY_NOTICES.rst <THIRD_PARTY_NOTICES.rst>`_.
