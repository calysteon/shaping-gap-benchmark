Shaping Gap Benchmark
=====================

Reusable construction over frozen computation
-----------------------------------------------

**Learn how to construct an operation, then reuse that knowledge in a different
executable setting without changing the source weights.**

Checkpoint 09 acquires and certifies operator-construction programs from frozen
pretrained components. A retained expression transfers from four-dimensional
source requirements and two-party validation into twelve three-party programs
with two-dimensional ports and new source bindings.

`Read the paper <checkpoints/09-reusable-construction/paper/shaping-gap-benchmark-ix.pdf>`_
· `Run the code <checkpoints/09-reusable-construction/README.md>`_
· `See the results <checkpoints/09-reusable-construction/results.json>`_

Nathaniel Oh · Checkpoint 09

.. image:: checkpoints/09-reusable-construction/constructor-transfer.png
   :alt: All five variants meet the same quantum contract; retaining the required construction rule avoids rediscovery
   :width: 100%

What the experiment shows
--------------------------

The engine synthesizes two small expressions from source interactions and
algebraic requirements, certifies their applicability and seals the library.
The expressions first construct operators for a known two-party magic-square
protocol. One then supplies source operators for a different known three-party
Mermin-GHZ protocol: **36 retained-rule invocations, zero rediscoveries and
480,000/480,000 simulated sampled wins** across twelve source programs.
Exact probabilities and independent circuit replay accompany the samples.

Removing the required rule causes twelve rediscoveries; removing an unused rule
causes none. An empty-start continual learner discovers once and catches up.
All five variants reach the same task quality. The result identifies reusable
construction knowledge and the rediscovery work it avoids; the controls and
upfront acquisition cost remain part of the result.

The acquired expressions are known algebraic projectors, synthesized within a
declared small language. Task specifications, protocol topology and generic
spectral primitives are supplied. Source coefficients stay fixed. Compilation
is classical and quantum execution is ideal software simulation. The measured
generalization is across executable constructions, source bindings and local
dimension. Broader language performance, sustained compounding and physical
quantum/resource benefits are further research questions.

Reproduce the checkpoint
-------------------------

From the repository root::

    python3 -m venv .venv
    .venv/bin/python -m pip install -r checkpoints/09-reusable-construction/requirements.txt
    .venv/bin/python checkpoints/09-reusable-construction/code/verify.py
    .venv/bin/python checkpoints/09-reusable-construction/code/reproduce.py --out /tmp/shaping-gap-09-fresh

The complete numerical experiment needs NumPy and the included compact source
banks. It uses no hosted model service, full-model download or quantum hardware.
The `checkpoint guide <checkpoints/09-reusable-construction/README.md>`_ explains
the learned objects, supplied building blocks, all controls and full evidence.
The `cost ledger <checkpoints/09-reusable-construction/cost-ledger.json>`_ records
acquisition, storage, rediscovery and measured execution, with preparation and
memory gaps explicit.

How the work connects
-----------------------

Earlier checkpoints develop effect interfaces, compatible execution updates,
component learning and missing-capability construction. Checkpoint 08 acquires
reliable control from task feedback without a successful reference controller.
Checkpoint 09 asks what can transfer beyond an acquired task program: a reusable,
certified way to construct an operation over new source computation.

The broader research direction is capability development through software
construction over computation already available. Next questions include richer
constructors, repeated compatible acquisition and cumulative lifecycle benefit
against learners that also retain discoveries.

**Published foundation:**
`Dynamic Shaping: Acquiring Interfaces and Constructing Execution over Frozen Pretrained Components <https://arxiv.org/abs/2611.20573>`_
by Nathaniel Oh. Checkpoint 09 is a separate repository paper; historical papers,
code and results remain at their original paths.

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
   * - **09 · Latest**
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

Checkpoint 09: Nathaniel Oh. Earlier checkpoint papers retain their original
author lists. Cite the paper associated with the checkpoint used; Checkpoint 09
has its own `citation file <checkpoints/09-reusable-construction/CITATION.cff>`_.
The published Dynamic Shaping paper is `arXiv:2611.20573 <https://arxiv.org/abs/2611.20573>`_.
`CITATION.cff <CITATION.cff>`_ retains that paper's preferred citation.
Model provenance and licensing are in
`THIRD_PARTY_NOTICES.rst <THIRD_PARTY_NOTICES.rst>`_.
