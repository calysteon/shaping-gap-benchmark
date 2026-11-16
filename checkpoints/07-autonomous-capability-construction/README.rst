Checkpoint 07: Autonomous Construction and Reconstruction
==========================================================

**Shaping is the autonomous construction of missing capability from an existing
computational substrate. This checkpoint demonstrates its reconstruction form:
a damaged Doom controller acquires a different executable computation that
restores play while the removed components remain unavailable.**

`Read Paper VII <paper/shaping-gap-benchmark-vii.pdf>`_ · `Code <code/>`_
· `Results <results/analysis.json>`_ · `Gameplay <media/doom-lesion-recovery.mp4>`_

The reconstructed object is the execution arrangement and its interface. The
original materialized pretrained coefficients remain fixed. The visual adapter
and action/value readouts are trained before damage and fixed during repair.

.. image:: results/reconstruction.png
   :alt: Held-out reconstruction outcomes, including interface and random-replacement controls
   :width: 100%

Measured result
---------------

Three independently trained controllers each play 100 held-out episodes of
ViZDoom Basic: move left/right and shoot one target at a randomized position.
The same 100 game seeds are used for each controller and procedure.

.. list-table:: Successful controller/episode pairs
   :header-rows: 1

   * - Procedure
     - Seed71
     - Seed72
     - Seed73
     - Total
   * - Intact
     - 100
     - 100
     - 100
     - **300/300**
   * - Damaged
     - 23
     - 0
     - 5
     - **28/300**
   * - Interface construction only
     - 87
     - 100
     - 90
     - **277/300**
   * - Random replacement + acquired interface
     - 100
     - 100
     - 97
     - **297/300**
   * - Effect-guided replacement + acquired interface
     - 100
     - 100
     - 98
     - **298/300**

All three repair procedures construct an execution automatically. Random refers
to how component identities are proposed; interface fitting and feedback-based
retention are still acquired. The result establishes reconstruction in this
setting; guided and random replacement nearly tie.

What changes during repair
---------------------------

Development episodes select a damaging subset; two of four active native
fragments are removed in each controller. Removed rows are physically excluded.
The repair algorithm uses 2,048 saved pre-damage observations with hidden-response
and partial targets. Acquired quadratic effect interfaces rank surviving
replacement candidates. Four constructions per arm receive 160 feedback episodes;
the selected arrangement and one shared affine interface are sealed before test.

The repaired execution uses four active fragments. In the seed 71 construction,
bindings [12,5,11,17] become [12,7,20,17], while 5 and 11 remain disabled. The
interface has 20 values (4x 4 coefficients and 4 offsets). The source transformer
graph and native down projection are outside this new game controller.

Run a controller
----------------

From the repository root::

    python3 -m venv .venv
    .venv/bin/python -m pip install -r checkpoints/07-autonomous-capability-construction/requirements.txt
    .venv/bin/python checkpoints/07-autonomous-capability-construction/code/play.py --controller intact --seed 900000
    .venv/bin/python checkpoints/07-autonomous-capability-construction/code/play.py --controller damaged --seed 900000
    .venv/bin/python checkpoints/07-autonomous-capability-construction/code/play.py --controller guided-replacement --seed 900000

Each command opens the game. Choose any seed;900000 is the first recorded
held-out seed. Some positions still permit the damaged controller to succeed.
Add ``--headless`` for no window or ``--video episode.mp4`` for recording. The
player needs no hosted model or full language-model download. ViZDoom supplies
the environment and scenario resources.

Replay all 1,500 recorded outcomes::

    OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python checkpoints/07-autonomous-capability-construction/code/replay.py --out checkpoints/07-autonomous-capability-construction/runs/replay.json

Run fresh autonomous reconstruction from the supplied intact controller::

    OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python checkpoints/07-autonomous-capability-construction/code/repair.py --parent checkpoints/07-autonomous-capability-construction/assets --out checkpoints/07-autonomous-capability-construction/runs/new-repair

Train another intact controller from game rewards, keeping native fragments fixed::

    OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python checkpoints/07-autonomous-capability-construction/code/doom.py train --out checkpoints/07-autonomous-capability-construction/runs/new-intact --seed 74 --updates 80

Fresh result folders must not already exist. Training learns the visual adapter
and readouts; reconstruction freezes them. The supplied derived bank inherits
source-model training and preparation, whose provenance is recorded separately.

Causal checks, verification and costs
-------------------------------------

Post-pilot no-fit interventions on retained constructions yield 218/300 successes
when recruited components are disabled and 172/300 with identity observation maps.
Effects vary by controller: removing the map improves seed 73. The complete
diagnostic is in ``data/causal-audit/`` and is distinct from the original protocol.

All 1,500 original outcomes replay exactly. Original 1,024-coordinate native
responses agree within 1.6e-15 relative error; analytic partials agree with
centered differences within 1.2e-9. Hash checks verify fixed arrays and absent
rows. Blanking images yields zero successes for intact/repaired controllers.
Portable fresh training and repair reproduce the original arrays and choices.

Deployed controller arrays total 52,624 bytes; compressed NPZ assets total roughly
53KB. This includes the learned visual adapter, readout, normalizer, selected
native responses and shared map. The rehearsal history separately occupies
10,240,000 raw array bytes per controller. Recorded training takes 28-30 seconds
and the complete reconstruction study 10-11 seconds on the recorded Apple Silicon
CPU environment. Peak process RSS is separate from these payloads. All source,
development, lesion-selection, candidate and validation costs are retained in
``results/cost-ledger.json`` and the raw records.

Scope and continuation
-----------------------

This is rehearsal-assisted reconstruction in one single-target scenario. The
intact controller's initial visual adapter/readouts are reward-trained. Neither
full-game Doom skill, pretrained-weight necessity, general language improvement
nor an advantage over all repair methods follows from this experiment.

The next single question is acquisition from a task contract and new experience
without intact-response targets. Its unexecuted design is preserved in
``protocols/next-experiment.json``. Earlier checkpoints retain their papers and
evidence; Paper VII explains how their construction, compatibility and reuse
mechanisms lead to the current externally grounded reconstruction loop.

Artifact layout
----------------

* ``paper/``: Paper VII and full LaTeX source, bibliography and figure generator.
* ``code/``: portable training, repair, player, replay and causal interventions.
* ``assets/``: sealed compact controllers and native banks.
* ``data/``: original training/repair records, candidates, source snapshots and checks.
* ``protocols/``: original protocol, replication and post-pilot/next-study status.
* ``results/``: analyses, lifecycle ledger, verification and figure.
* ``media/``: first six recorded test seeds in order, with all outcomes shown.

Nathaniel Oh and Paul Attie.
