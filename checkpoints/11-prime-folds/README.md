# Shaping Gap Benchmark XI · Prime Folds

**A prime fold is a primitive execution cycle bound to a frozen circuit, a starting phase, and a verified task contract.**

The runtime chooses one of two paths at each step. Both paths use a shared bank. A learned bridge carries the current state when execution changes paths. A structural cycle is primitive if it is not a repetition of a shorter cycle. We count rotations once when enumerating cycles and record the exact phase when qualifying a deployment. For example, `LRLR` repeats `LR`. `LLR` and `LRL` are phases of the same cycle, and their replay behavior can differ.

We use standard necklace enumeration to generate candidates with no duplicate rotations or powers. If $p_n$ is the number of primitive binary cycles of length $n$, then $2^n=\sum_{d\mid n}d\,p_d$. The formal Euler product $\prod_{n\ge1}(1-u^n)^{-p_n}=1/(1-2u)$ checks the enumeration. Replay checks whether the scheduled computation satisfies the task contract. [Necklace enumeration](https://www.sciencedirect.com/science/article/abs/pii/019667749290047G) · [Bowen–Lanford zeta functions](https://people.math.harvard.edu/~knill/history/lanford/papers/BowenLanford.pdf)

## What this checkpoint does

- Enumerates primitive cycles through period 18 and screens two starting phases per mixed cycle in bounded batches.
- Retains a shortlist per period and replays every phase of each shortlisted cycle against development inputs. The contract requires exact outputs on modular addition, modular subtraction, and running XOR, including when either path is temporarily unavailable.
- Seals the retained cycles, starting phases, circuit digest and development record before terminal evaluation.
- Replays the seal in a separate process. A larger promotion panel determines which fold serves each task and fault mode over a local JSON Lines interface.

[Measured results](RESULTS.md) · [Protocol and evidence](data/) · [Executable](prime_folds.py)

## Reproduce

The included frozen research circuit and NumPy are sufficient to reproduce the published search and deployment. The circuit contains twelve 32-value projection slices extracted from Amazon Ergo MXFP4 and the learned interfaces and bridges used in the experiment. [Circuit provenance](data/CIRCUIT.json) · [Amazon Ergo Open-Weights License](assets/AMAZON-ERGO-LICENSE.md)

From the repository root:

```sh
python3 -m venv /tmp/prime-folds-venv
/tmp/prime-folds-venv/bin/python -m pip install -r checkpoints/11-prime-folds/requirements.txt

checkpoint=checkpoints/11-prime-folds
circuit="$checkpoint/assets/ergo-fold-study.npz"
run=runs/checkpoint11-fresh

/tmp/prime-folds-venv/bin/python "$checkpoint/structural_check.py"
/tmp/prime-folds-venv/bin/python "$checkpoint/prime_folds.py" mine --circuit "$circuit" --out "$run"
/tmp/prime-folds-venv/bin/python "$checkpoint/prime_folds.py" assess --circuit "$circuit" --run "$run"
/tmp/prime-folds-venv/bin/python "$checkpoint/prime_folds.py" promote --circuit "$circuit" --run "$run"
/tmp/prime-folds-venv/bin/python "$checkpoint/prime_folds.py" verify --circuit "$circuit" --run "$run"
```

Use a new output directory for acquisition. To replay the saved checkpoint evidence, run `verify` with `--run "$checkpoint/data"` and the same circuit. To exercise a deployment, stream requests:

```sh
printf '%s\n' '{"task":"add","a":19,"b":23,"mode":"right_out"}' |
  /tmp/prime-folds-venv/bin/python "$checkpoint/prime_folds.py" deploy --circuit "$circuit" --run "$run"
```

Requests use unsigned 24-bit operands. Addition and subtraction wrap modulo $2^{24}$. Running XOR returns the accumulated parity over corresponding bits, starting at the least significant bit. The `left_out` and `right_out` modes temporarily make one route unavailable at the positions declared in the plan.

Dispatch requires a passing schedule for the requested condition. A period-one circuit can be promoted as a contingency when mixed schedules fail. The fault mode is declared with the request, so the runtime can choose the surviving path before starting. Claims for an unannounced failure would require a separate protocol.

## Research boundary

This checkpoint adds discovery, phase-aware verification and replay for primitive schedules on an existing learned circuit. The fold hash commits to identity. Replaying the frozen plan and measuring exact results establish the observed contract. The study covers three numerical routines and the declared fault windows. It leaves model-wide compression, novel coding capability, and the cost of broader acquisition as separate questions.
