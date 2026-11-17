Shaping Gap Benchmark
=====================

**Paper:** `Dynamic Shaping: Acquiring Interfaces and Constructing Execution over Frozen Pretrained Components <https://arxiv.org/abs/2611.20573>`_

Nathaniel Oh · `arXiv:2611.20573 <https://arxiv.org/abs/2611.20573>`_
· `PDF <https://arxiv.org/pdf/2611.20573>`_

Autonomous construction of missing capability
---------------------------------------------

**Shaping acquires executable computation that supplies a missing capability
from an existing substrate. Checkpoint 8 demonstrates first task acquisition:
an untrained component runtime learns reliable Doom control without a successful
reference controller.**

The runtime acquires interfaces and arrangements over frozen pretrained neural
components. In this study, its random visual projection and action decoder also
stay fixed. Game feedback drives acquisition; no intact responses, teacher
actions or demonstrations are supplied.

**Latest: Checkpoint 08 - First acquisition without a successful reference.**
`Read Paper VIII <checkpoints/08-contract-driven-capability-construction/paper/shaping-gap-benchmark-viii.pdf>`_
· `Run the code <checkpoints/08-contract-driven-capability-construction/README.md>`_
· `Complete results <checkpoints/08-contract-driven-capability-construction/results.json>`_

.. image:: checkpoints/08-contract-driven-capability-construction/acquisition.png
   :alt: Three initializations acquire reliable control from task feedback; joint and fixed-binding interface acquisition trajectories
   :width: 100%

What the experiment shows
--------------------------

Three initial arrangements have never been trained on the task. They succeed
on **86/300** held-out controller/episode pairs in ViZDoom Basic, a single-target
move-and-shoot scenario. Autonomous acquisition produces retained constructions
that succeed on **295/300**. All three acquired controllers exceed the 80/100
reliability contract on fresh episodes.

.. list-table:: Held-out controller/episode successes
   :header-rows: 1

   * - Runtime
     - Seed 81
     - Seed 82
     - Seed 83
     - Total
   * - Initial untrained arrangement
     - 27/100
     - 33/100
     - 26/100
     - 86/300
   * - Acquired interfaces, fixed bindings
     - 100/100
     - 95/100
     - 100/100
     - 295/300
   * - Acquired interfaces and bindings
     - 99/100
     - 97/100
     - 99/100
     - 295/300

Both acquisition arms reach the same aggregate success. Discrete rebinding has
different effects by controller; it is not needed for every successful
construction. The stricter prospective condition that the initial arrangement
succeed at most 30/100 times is missed by seed 82, whose initial score is 33/100.
That condition remains in the record.

What changes during acquisition
--------------------------------

Pixels pass through a fixed random projection, an acquired input interface,
four frozen native scalar responses, an acquired shared interface and a fixed
action decoder. Standard PPO learns **110 interface values**, with five
auxiliary critic values. The joint arm also acquires response/partial profiles,
ranks component rebindings from task gradients, transports the interface and
accepts or rolls back using development feedback. The source coefficients never
change; interface learning is training and its costs are included.

All choices are sealed before the terminal episodes. Separate-process replay
reproduces all **1,200** recorded initial/retained outcomes, including duplicated
paired initial-controller records. A complete fresh acquisition from the
portable bank reproduces every retained array, all eight binding-selection
decisions and all 200 seed-81 initial/retained outcomes exactly. No-fit
interventions and fixed-array hashes accompany the results.

Run it locally
---------------

From the repository root::

    python3 -m venv .venv
    .venv/bin/python -m pip install -r checkpoints/08-contract-driven-capability-construction/requirements.txt
    .venv/bin/python checkpoints/08-contract-driven-capability-construction/code/play.py --arm joint --controller-seed 81 --game-seed 980000

Add ``--initial`` to run the exact starting arrangement, or choose another
game seed. Add ``--headless`` for no window. The
`checkpoint guide <checkpoints/08-contract-driven-capability-construction/README.md>`_ includes fresh acquisition and replay commands.
The compact numerical bank runs on CPU without a hosted service or full-model
download. This is a newly acquired game controller over source fragments.

Costs and scope
----------------

The retained raw arrays occupy **57,240 bytes**, including the source bank,
pixel standardization, fixed visual/action arrays, acquired interfaces, bindings
and critic. This is array storage, not whole-process memory. Each acquisition
uses 655,360 requested game ticks plus 4,096 calibration ticks; development,
rejected candidates, terminal validation and verification are separate entries
in the `cost ledger <checkpoints/08-contract-driven-capability-construction/cost-ledger.json>`_.

The scenario is ViZDoom Basic, not the full game. Three initializations use the
same 100 held-out game seeds. The result measures first acquisition of reliable
control under this contract. Pretraining necessity, general language improvement
and commercial or energy savings are further questions.

How the checkpoints connect
----------------------------

The first two checkpoints acquire effect descriptions and construct native
programs satisfying functional contracts. The next two establish compatibility
and experience-selected reuse. Checkpoint 5 brings that cycle into a component
runtime; Checkpoint 6 adds a further compatible acquisition. Checkpoint 7
demonstrates reconstruction after damage using recorded intact responses.
Checkpoint 8 removes that reference and acquires reliable control from task
feedback:

**missing capability -> autonomous construction -> fresh validation -> retained execution.**

The next question is whether this acquired knowledge makes a second, distinct
capability cheaper to acquire while preserving the first. Earlier papers and
evidence remain at their original paths, with each paper defining its own scope.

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
   * - **08 · Central result**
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

The Dynamic Shaping arXiv paper is authored by Nathaniel Oh. Earlier checkpoint
papers are authored by Nathaniel Oh and Paul Attie. Cite the paper associated
with the work you use. `CITATION.cff <CITATION.cff>`_ points to the arXiv paper.
Model provenance and licensing are in
`THIRD_PARTY_NOTICES.rst <THIRD_PARTY_NOTICES.rst>`_. Weights are downloaded separately.
