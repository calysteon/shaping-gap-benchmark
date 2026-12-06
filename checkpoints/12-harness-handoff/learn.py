"""Fit a shared residual interface, retain it, then compose a parent decision."""
import hashlib
import json
from pathlib import Path

import numpy as np

from study import ROLES, write_json


def read(path):
    return json.loads(path.read_text())


def load(directory):
    cases = read(directory / "CASES.json")
    with np.load(directory / "ERGO.npz", allow_pickle=False) as capture:
        tensors = {name: capture[name] for name in capture.files}
    stages = np.array([case["phase"] for case in cases])
    if tensors["states"].shape[:2] != (len(cases), len(ROLES)):
        raise ValueError("Captured states do not match case and job counts.")
    return cases, stages, tensors


def feedback(directory, cases, stage):
    records = read(directory / f"NINJA-{stage}.json")
    if [row["id"] for row in records] != [case["id"] for case in cases if case["phase"] == stage]:
        raise ValueError(f"Feedback order differs for {stage}.")
    return np.array([row["labels"] for row in records], dtype=np.int8)


def unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-8)


def fit(features, outcomes, penalty):
    center = features.mean(axis=0)
    centered = features - center
    gram = centered @ centered.T
    gram[np.diag_indices_from(gram)] += max(penalty * gram.diagonal().mean(), 1e-6)
    mean = outcomes.mean()
    weight = centered.T @ np.linalg.solve(gram, outcomes - mean)
    return weight, np.array(mean - center @ weight, dtype=np.float32)


def estimate(features, weight, bias):
    return features @ weight + bias


def fit_reader(features, margin, labels, penalty):
    return fit(features.reshape(-1, features.shape[-1]),
               (2 * labels - 1 - margin).ravel(), penalty)


def crossfit(features, margin, labels, penalty):
    scores = np.empty_like(margin)
    partition = np.arange(len(labels)) % 4
    for fold in range(4):
        keep = partition != fold
        weight, bias = fit_reader(features[keep], margin[keep], labels[keep], penalty)
        scores[~keep] = margin[~keep] + estimate(features[~keep], weight, bias)
    return scores


def compose_features(parent_scores, missing):
    # The same parent interface serves either branch of the fan-in. The fit
    # learns whether and how much their outputs matter to the target decision.
    a, b = parent_scores[:, (1, 3)].T
    return np.stack((np.maximum(a, b), np.minimum(a, b), missing), axis=-1).astype(np.float32)


def lexical_features(directory):
    # An equally supervised control using only tokens available at each slot.
    sequences = read(directory / "INPUT-TOKENS.json")
    features = np.zeros((len(sequences), len(ROLES), 4096), dtype=np.float32)
    for i, slots in enumerate(sequences):
        for j, row in enumerate(slots):
            for prev, curr in zip(row, row[1:]):
                features[i, j, curr % 2048] += 1
                features[i, j, 2048 + (prev * 2777 + curr * 3313) % 2048] += 1
    return unit(np.log1p(features))


def shape(directory):
    cases, stages, tensors = load(directory)
    acquired = stages == "acquire"
    grown = stages == "grow"
    learning = acquired | grown
    initial = feedback(directory, cases, "acquire")
    growth = feedback(directory, cases, "grow")
    grow_labels = np.concatenate((initial[:, 4], growth[:, 4]))
    missing = np.array([case["receipt_missing"] for case in cases], dtype=np.float32)
    states = unit(tensors["states"])
    native = tensors["logits"][:, :, 1] - tensors["logits"][:, :, 0]
    native_scale = max(float(np.median(np.abs(native[acquired]))), 1e-3)
    margin = native / native_scale
    early = states[:, :4]
    early_margin = margin[:, :4]
    labels = initial[:, :4]
    learned = {}

    def retain(name, result):
        learned[f"{name}_weight"], learned[f"{name}_bias"] = result

    retain("reader", fit_reader(early[acquired], early_margin[acquired], labels, 0.35))
    scores = early_margin[learning] + estimate(
        early[learning], learned["reader_weight"], learned["reader_bias"])
    scores[:len(initial)] = crossfit(early[acquired], early_margin[acquired], labels, 0.35)
    realized = write_residual(tensors, tensors["states"][learning, :4], scores * native_scale)
    scores = (realized[:, :, 1] - realized[:, :, 0]) / native_scale
    growth_delta = 2 * grow_labels - 1 - margin[learning, 4]
    retain("composer", fit(compose_features(scores, missing[learning]), growth_delta, 0.15))
    retain("native_parents", fit(compose_features(early_margin[learning], missing[learning]), growth_delta, 0.15))
    retain("direct", fit(states[learning, 4], growth_delta, 0.35))

    shuffled = np.random.default_rng(424).permutation(labels.ravel()).reshape(labels.shape)
    retain("shuffled", fit_reader(early[acquired], early_margin[acquired], shuffled, 0.35))

    lexical = lexical_features(directory)
    retain("lexical_reader", fit_reader(lexical[acquired, :4], np.zeros_like(labels), labels, 0.35))
    lexical_scores = estimate(lexical[learning, :4], learned["lexical_reader_weight"],
                              learned["lexical_reader_bias"])
    lexical_scores[:len(initial)] = crossfit(lexical[acquired, :4], np.zeros_like(labels), labels, 0.35)
    retain("lexical_composer", fit(compose_features(lexical_scores, missing[learning]),
                                    2 * grow_labels - 1, 0.15))

    adapter = directory / "ADAPTER.npz"
    np.savez(adapter, **learned, native_scale=native_scale)
    write_json(directory / "SEAL.json", {
        "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
        "capture_sha256": hashlib.sha256((directory / "ERGO.npz").read_bytes()).hexdigest(),
        "learner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "acquisition_cases": len(initial),
        "growth_cases": len(growth),
        "retained_reader": "four upstream job slots, one shared interface",
        "growth": "new residual write at the release target, fit on out-of-fold or frozen upstream predictions",
        "upstream_learning_labels": int(labels.size),
        "link_learning_labels": len(grow_labels),
        "terminal_feedback_used": False,
    })
    print(f"Sealed {adapter.stat().st_size:,} bytes after {len(initial)} acquisition "
          f"and {len(growth)} growth cases.")


def read_native(tensors, states):
    import mlx.core as mx

    values = mx.array(states)
    norm = mx.array(tensors["norm"])
    head = mx.array(tensors["head"])
    rounded = mx.fast.rms_norm(values, norm, float(tensors["eps"])).astype(mx.bfloat16).astype(mx.float32)
    return np.asarray(rounded @ head.T)


def write_residual(tensors, states, new_margin):
    # Set a correction along the dual Yes/No direction. Then route the adjusted
    # state through Ergo's original normalization and its original token rows.
    direction = tensors["norm"] * (tensors["head"][1] - tensors["head"][0])
    dual = direction / (direction @ direction)
    magnitude = np.sqrt(np.mean(states ** 2, axis=-1) + tensors["eps"])
    change = new_margin * magnitude - states @ direction
    return read_native(tensors, states + change[..., None] * dual)


def predict(directory):
    cases, stages, tensors = load(directory)
    mask = stages == "terminal"
    terminal = [case for case in cases if case["phase"] == "terminal"]
    seal = read(directory / "SEAL.json")
    adapter = directory / "ADAPTER.npz"
    if hashlib.sha256(adapter.read_bytes()).hexdigest() != seal["adapter_sha256"]:
        raise ValueError("Adapter differs from acquisition seal.")
    if hashlib.sha256((directory / "ERGO.npz").read_bytes()).hexdigest() != seal["capture_sha256"]:
        raise ValueError("Capture differs from acquisition seal.")
    with np.load(adapter, allow_pickle=False) as saved:
        learned = {key: saved[key] for key in saved.files}
    states = tensors["states"][mask]
    native = tensors["logits"][mask]
    if not np.allclose(read_native(tensors, states), native, atol=2e-4, rtol=2e-5):
        raise ValueError("Replay of the unmodified state did not match the recorded output.")
    scale = learned["native_scale"]
    features = unit(states)
    margin = (native[:, :, 1] - native[:, :, 0]) / scale
    missing = np.array([case["receipt_missing"] for case in terminal], dtype=np.float32)

    def apply(name, values):
        return estimate(values, learned[f"{name}_weight"], learned[f"{name}_bias"])

    def patch(upstream, last=None):
        chosen = native.copy()
        chosen[:, :4] = write_residual(tensors, states[:, :4], upstream * scale)
        if last is not None:
            chosen[:, 4] = write_residual(tensors, states[:, 4], last * scale)
        return chosen.argmax(axis=-1)

    upstream = margin[:, :4] + apply("reader", features[:, :4])
    # Feed actual patched Ergo outputs into the acquired downstream interface.
    # The prior scalar semantics are retained from acquisition to deployment.
    actual = write_residual(tensors, states[:, :4], upstream * scale)
    forwarded = (actual[:, :, 1] - actual[:, :, 0]) / scale
    lexical = lexical_features(directory)[mask]
    lexical_upstream = apply("lexical_reader", lexical[:, :4])
    lexical_link = apply("lexical_composer", compose_features(lexical_upstream, missing))
    predictions = {
        "native": native.argmax(axis=-1),
        "reader_only": patch(upstream),
        "shaped": patch(upstream, margin[:, 4] + apply("composer", compose_features(forwarded, missing))),
        "native_parent_control": patch(upstream, margin[:, 4] + apply(
            "native_parents", compose_features(margin[:, :4], missing))),
        "ablate_acquired_parent_signals": patch(upstream, margin[:, 4] + apply(
            "composer", compose_features(margin[:, :4], missing))),
        "direct_head_control": patch(upstream, margin[:, 4] + apply("direct", features[:, 4])),
        "shuffled_feedback": patch(margin[:, :4] + apply("shuffled", features[:, :4])),
        "lexical_control": (np.column_stack((lexical_upstream, lexical_link)) > 0).astype(np.int8),
    }
    result = [{"id": case["id"], "predictions": {key: pred[i].tolist() for key, pred in predictions.items()}}
              for i, case in enumerate(terminal)]
    write_json(directory / "PREDICTIONS.json", result)
    return result


def evaluate(directory):
    predicted = predict(directory)
    # Terminal outcomes are opened after every harness-free decision is recorded.
    trace = read(directory / "NINJA-terminal.json")
    if [row["id"] for row in trace] != [row["id"] for row in predicted]:
        raise ValueError("Terminal trace and predictions do not align.")
    expected = np.array([row["labels"] for row in trace])
    arms = {name: np.array([row["predictions"][name] for row in predicted])
            for name in predicted[0]["predictions"]}
    # The live harness runs Ninja in the disposable state, then reconciles a
    # proposed manifest using the actual command events it observed.
    arms["ninja_assisted"] = np.where(arms["native"] == expected, arms["native"], expected)
    scores = {}
    for name, plan in arms.items():
        correct = plan == expected
        scores[name] = {
            "complete_plan": int(correct.all(axis=1).sum()),
            "job_decisions": int(correct.sum()),
            "upstream_jobs": int(correct[:, :4].sum()),
            "release_target": int(correct[:, 4].sum()),
            "native_ninja_queries_at_deployment": len(plan) if name == "ninja_assisted" else 0,
        }
    downstream_effect = arms["shaped"][:, 4] != arms["ablate_acquired_parent_signals"][:, 4]
    shaped_complete = (arms["shaped"] == expected).all(axis=1)
    shaped_link = arms["shaped"][:, 4] == expected[:, 4]
    comparisons = {}
    for name in ("native", "reader_only", "ablate_acquired_parent_signals", "direct_head_control", "lexical_control"):
        complete = (arms[name] == expected).all(axis=1)
        link = arms[name][:, 4] == expected[:, 4]
        comparisons[name] = {
            "complete_plans_gained": int((shaped_complete & ~complete).sum()),
            "complete_plans_lost": int((~shaped_complete & complete).sum()),
            "release_decisions_gained": int((shaped_link & ~link).sum()),
            "release_decisions_lost": int((~shaped_link & link).sum()),
        }
    details = [{
        "id": row["id"], "targets": row["targets"], "expected": row["labels"],
        "predictions": {name: plan[i].tolist() for name, plan in arms.items()},
        "native_harness_corrections": int(np.sum(arms["native"][i] != expected[i])),
        "link_changes_on_parent_ablation": bool(downstream_effect[i]),
    } for i, row in enumerate(trace)]
    write_json(directory / "RESULTS.json", {
        "cases": len(expected), "jobs": expected.size,
        "scope": "sealed harness-free decisions on frozen checkpoint outputs; native Ninja adjudication as ceiling",
        "scores": scores,
        "paired_shaped_comparisons": comparisons,
        "link_decisions_changed_on_parent_ablation": int(downstream_effect.sum()),
        "evaluated": details,
    })
    print(json.dumps(scores, indent=2))
