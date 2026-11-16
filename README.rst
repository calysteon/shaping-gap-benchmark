Shaping Gap Benchmark
=====================

Autonomous construction of missing capability
---------------------------------------------

**Shaping constructs an executable computation that supplies a missing
capability from an existing substrate. Checkpoint 7 demonstrates its
reconstruction form: damaged Doom controllers automatically acquire a different
computation that restores play while the removed components remain unavailable.**

The runtime acquires arrangements and interfaces over frozen pretrained neural
components. Its original source coefficients remain fixed. Earlier checkpoints
establish effect descriptions, functional construction, compatibility,
experience-based selection and further retained acquisition.

**Latest: Checkpoint 07 - Autonomous capability reconstruction.**
`Read Paper VII <checkpoints/07-autonomous-capability-construction/paper/shaping-gap-benchmark-vii.pdf>`_
· `Run the code <checkpoints/07-autonomous-capability-construction/README.rst>`_
· `Watch gameplay <checkpoints/07-autonomous-capability-construction/media/doom-lesion-recovery.mp4>`_
· `Download the player <checkpoints/07-autonomous-capability-construction/downloads/doom-player.zip>`_

.. image:: checkpoints/07-autonomous-capability-construction/results/reconstruction.png
   :alt: Intact, damaged and autonomously reconstructed Doom control, with all repair controls
   :width: 100%

What the experiment shows
--------------------------

Three independently trained, pixels-only controllers each play 100 held-out
episodes of ViZDoom Basic: move, align and shoot one target. Removing two of
four active pretrained fragments reduces success from **300/300 to 28/300**.
Automatically acquired replacement bindings and a shared interface restore
**298/300**, with the removed rows still absent and the four-component cap retained.

.. list-table:: Held-out controller/episode successes
   :header-rows: 1

   * - Procedure
     - Successes
   * - Intact
     - 300/300
   * - Damaged
     - 28/300
   * - Interface construction only
     - 277/300
   * - Random replacement + acquired interface
     - 297/300
   * - Effect-guided replacement + acquired interface
     - 298/300

All three repair procedures are autonomous constructions. Their comparison
explains how recovery occurs; guided and random replacement nearly tie.

Before damage, PPO trains a visual adapter and action/value readouts around
the frozen fragments. These trained arrays remain unchanged during repair.
Acquisition uses 2,048 saved pre-damage observations with hidden-response and
partial targets. It constructs candidates, fits compatibility, selects from
feedback and seals the result before fresh episodes, without human selection
of a case-specific repair.

Post-pilot interventions, fixed-parameter hashes, absent-row checks and exact
replay make the retained construction inspectable. All **1,500** original
controller/episode outcomes replay exactly. The artifact includes fresh
acquisition, recorded controls and the complete resource ledger.

Run it locally
---------------

From the repository root::

    python3 -m venv .venv
    .venv/bin/python -m pip install -r checkpoints/07-autonomous-capability-construction/requirements.txt
    .venv/bin/python checkpoints/07-autonomous-capability-construction/code/play.py --controller guided-replacement --seed 900000

Use ``--controller intact`` or ``--controller damaged`` to inspect the same
game seed before and after damage. Choose your own seed; add ``--headless``
for no window. The supplied compact bank runs on CPU without a hosted service
or a full language-model download. The `checkpoint guide <checkpoints/07-autonomous-capability-construction/README.rst>`_
also provides full replay, fresh reconstruction and initial training commands.

Costs and scope
----------------

Deployed controller arrays occupy **52,624 bytes**, approximately 53 KB as NPZ
files. This includes the visual adapter, readouts, normalizer, selected native
responses and shared map. Rehearsal history separately occupies **10.24 MB**
of raw arrays per controller. Archive, discovery, candidate trials, validation,
wall time and process RSS are reported separately in the
`cost ledger <checkpoints/07-autonomous-capability-construction/results/cost-ledger.json>`_.

This is rehearsal-assisted reconstruction in one single-target scenario.
The original transformer graph and down projection are not executed by this
new game controller. The experiment measures neither full-game Doom skill nor
general language improvement. The next single question is construction from
the task contract and new experience without intact-response targets; its
`prospective protocol <checkpoints/07-autonomous-capability-construction/protocols/next-experiment.json>`_ is included.

How the checkpoints connect
----------------------------

The first two checkpoints acquire effect descriptions and construct native
programs satisfying functional contracts. The next two establish compatibility
and experience-selected reuse. Checkpoint 5 brings that cycle into a component
runtime; Checkpoint 6 adds a further compatible acquisition. Checkpoint 7 unites
these ideas in an externally observable loop:

**missing capability -> autonomous construction -> fresh validation -> retained execution.**

Checkpoint 6's temporal-processing and real-data forecasting studies remain
at their original paths, with all gains, regressions and costs. Each earlier
paper remains the source for its own claims.

Research checkpoints
--------------------

Each checkpoint is an advancement with its own paper, code, protocols, evidence
and publication commit. Earlier papers and evidence retain their original paths.
Follow the `commit history <https://github.com/calysteon/shaping-gap-benchmark/commits/main/>`_
and `machine-readable index <CHECKPOINTS.json>`_ to track the buildup.

.. list-table:: Published research checkpoints
   :header-rows: 1
   :widths: 10 40 30 20

   * - Checkpoint
     - Advance
     - Paper and evidence
     - Publication record
   * - **07 · Central result**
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

Nathaniel Oh and Paul Attie. Cite the paper associated with the checkpoint used.
`CITATION.cff <CITATION.cff>`_ points to the current paper. Papers are publicly
available here; arXiv identifiers will be added when assigned. Model provenance
and licensing are in `THIRD_PARTY_NOTICES.rst <THIRD_PARTY_NOTICES.rst>`_.
Weights are downloaded separately.
