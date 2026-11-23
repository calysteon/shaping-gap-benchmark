# Reusable Construction over Frozen Computation

**Acquire a way to construct an operation, then reuse it in a different executable setting without changing the source weights.**

Nathaniel Oh · [Read the paper](paper/shaping-gap-benchmark-ix.pdf) · [Results](results.json) · [Protocol](code/experiment-plan.json)

The engine acquires two small operator-construction programs from frozen-source interactions and algebraic requirements. It certifies and seals their expressions, validates them in a two-party magic-square setting, then reuses one in twelve three-party Mermin-GHZ programs. The source bindings, local dimension and task topology change; the acquired expression stays the same.

All twelve retained-library programs satisfy every promised input, with **480,000/480,000 simulated sampled wins, 36 reused rule invocations and zero rediscoveries**. Exact probabilities and independent replay accompany the counts. The protocol topology is supplied; the engine acquires the source-operator construction, rather than discovering the GHZ strategy.

![All five variants reach the same contract quality; their rediscovery counts differ.](constructor-transfer.png)

## What is learned

The supplied grammar enumerates real linear combinations of `H`, `HZ`, `ZH` and `ZHZ`, under Hermitian `H,Z` and the identity `Z²=I`. Source examples and a goal specify commutation or anticommutation with `Z`, Hermitian output and minimal Frobenius change from `H`.

Constrained fitting, rational reconstruction and exact symbolic certification recover:

```
P_minus(H,Z) = (H - Z H Z)/2
P_plus (H,Z) = (H + Z H Z)/2
```

These are known mathematical projectors. The acquired artifacts are their parameterized expression graphs and exact applicability certificates, synthesized from the declared language and requirements. Completed projection expressions are absent from the supplied acquisition primitives. Generic spectral reflection/sign, role requirements, source-map choices and quantum circuit topology are supplied explicitly.

The certificate holds in arbitrary finite dimension under its assumptions. The runtime records the rule's content hash in the generated source program. This distinguishes reuse of a constructor from reuse of a cached matrix.

## Controls

Each variant has twelve programs and evaluates all four promised inputs with 10,000 simulated samples per input.

| Transfer variant | Wins / rounds | Rule discoveries | Basis-word proposals | Reused invocations |
|---|---:|---:|---:|---:|
| Retained library | 480,000 / 480,000 | 0 | 0 | 36 |
| Required rule removed per program | 480,000 / 480,000 | 12 | 48 | 24 |
| Unused rule removed per program | 480,000 / 480,000 | 0 | 0 | 36 |
| Empty library per program | 480,000 / 480,000 | 12 | 48 | 24 |
| Empty-start continual learner | 480,000 / 480,000 | 1 | 4 | 35 |

Removal permits rediscovery through the same engine. Required-rule removal causes rediscovery; unused-rule removal does not. The empty-start continual learner learns once and catches up. Upfront acquisition separately paid **eight** basis-word proposals for **two** rules, whereas that learner needs only one rule for this transfer stream. The result establishes attributable reuse and avoided repeated rediscovery, rather than an overall cost advantage over every adaptive learner or sustained compounding.

## Reproduce

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r checkpoints/09-reusable-construction/requirements.txt
.venv/bin/python checkpoints/09-reusable-construction/code/verify.py
.venv/bin/python checkpoints/09-reusable-construction/code/reproduce.py --out /tmp/shaping-gap-09-fresh
```

Choose a new output directory for each fresh run. NumPy is the only numerical dependency; no model API, model download, quantum service or network access is used by the experiment. The recorded reproduction used Python 3.14.3 and NumPy 2.4.2. Other linear-algebra implementations can change floating-point residuals and fitted numerical metadata; the rational rules and contract outcomes are the comparison targets.

`verify.py` checks every release hash, unpacks the included evidence into a temporary directory, verifies acquisition/run seals, and independently replays the source maps and circuits. `reproduce.py` performs acquisition, magic-square validation, transfer through all five variants and the independent audit from scratch. It writes a new stage-time ledger and source snapshots. The included evidence is a fresh run of this portable code.

To inspect all evidence without running acquisition:

```sh
python3 -m zipfile -e checkpoints/09-reusable-construction/data/evidence.zip /tmp/shaping-gap-09-evidence
```

For the optional figure:

```sh
.venv/bin/python -m pip install -r checkpoints/09-reusable-construction/requirements-analysis.txt
.venv/bin/python checkpoints/09-reusable-construction/code/make_figure.py --run /tmp/shaping-gap-09-fresh --out /tmp/shaping-gap-09-figure
```

To rebuild the paper with a LaTeX installation, run `pdflatex -output-directory=.. main.tex` twice from `paper/source/`. This produces `paper/main.pdf`, the same manuscript as the named release PDF. The figure PDF is included.

## Evidence and costs

- [Results](results.json): full per-program source dependencies, generated expressions, operators, rule events, exact probabilities and sample totals.
- [Independent audit](VERIFICATION.json): 72 literal source contexts, 60 program variants, 240 input cases, 4,320 gate instances and 720 locality checks.
- [Cost ledger](cost-ledger.json): acquisition, source evaluations, storage, rediscovery and measured stage time, with preparation and memory gaps explicit.
- [Sealed evidence](data/evidence.zip): acquisition library/examples/seal, validation, all 240 gate traces, source geometry/provenance, run seal and timing environment.
- [Source assets](assets/manifest.json): six full-width extracted banks, coordinates, pinned model revisions, hashes and original numerical fidelity checks.
- [Release manifest](MANIFEST.json): hashes of all checkpoint files other than the manifest itself.

The independent audit rejects a corrupted rule, checks complex involutions in dimensions 3, 4 and 7, and replays source and circuit calculations through different implementations. Recorded maximum probability replay error is `1.67e-16`; all source-file hashes stay fixed.

## Interpretation and next questions

The advance is transferable knowledge of **how to construct** an operation over fixed source computation. It is a concrete, small instance of capability development through software construction over computation already available.

The source banks derive from ordinary pretrained models; only selected components and their new source-derived operators execute here. Pretraining-specific semantic benefit is untested. The known GHZ classical bound applies to separated parties without communication after inputs; the included centralized classical simulation is not subject to that restriction. All quantum results are ideal software simulation.

The next questions are richer acquired constructors, discovery of requirements and topology, repeated acquisition with earlier programs preserved, and cumulative quality versus full lifecycle work against learners that also retain discoveries. Application performance, physical quantum execution, hardware resource use and energy savings need separate measurements.

Earlier checkpoints and the [published Dynamic Shaping paper](https://arxiv.org/abs/2611.20573) remain available at their original paths. This checkpoint's paper is a separate repository publication.

## Source attribution

The transformed component arrays derive from Qwen/Qwen3-0.6B-MLX-4bit and Qwen/Qwen3-1.7B-MLX-4bit at revisions recorded in `assets/manifest.json`. Upstream Apache-2.0 terms and attribution are retained in [the model license](../../third-party/QWEN-LICENSE) and [repository notices](../../THIRD_PARTY_NOTICES.rst). Full source models are not redistributed. The code and paper identify their mathematical and research building blocks explicitly.
