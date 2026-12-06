"""Learn executable interfaces from Ninja's intermediate event feedback."""
import hashlib
from itertools import product
from pathlib import Path
import random

import numpy as np

from study import write_json


FIELDS = ("Spec edited", "ABI changed", "Source edited", "Header in depfile", "Restat enabled")
FACTS = 11
GEN, WRITE, COMPILE = 0, 1, 2
SEED = 901329


def make_typed_cases():
    rng = random.Random(SEED)
    domains = list(product(("none", "revision", "interface"), (False, True),
                           (False, True), (False, True)))
    bins = {
        "acquire": ("parser", "skia", "resources", "protocol"),
        "grow": ("inspector", "proxy", "cache", "shader"),
        "terminal": ("loader", "manifest", "renderer", "gpu"),
    }

    def branch(name, settings):
        change, source, depfile, restat = settings
        return {"name": name, "change": change, "source_edit": source,
                "track_header": depfile, "restat": restat}

    cases = []
    other_side = rng.sample(domains, len(domains))
    growth_table = list(product((False, True), repeat=3))
    unseen = set(zip(domains, other_side))
    for phase, size in (("acquire", 24), ("grow", 16), ("terminal", 32)):
        for i in range(size):
            a, b = rng.sample(bins[phase], 2)
            missing = i % 4 == 0
            if phase == "acquire":
                left, right = domains[i], other_side[i]
                missing = False
            elif phase == "grow" and i < len(growth_table):
                lsrc, rsrc, missing = growth_table[i]
                left, right = ("none", lsrc, True, True), ("none", rsrc, True, True)
                unseen.add((left, right))
            else:
                left, right = rng.choice(domains), rng.choice(domains)
                while (left, right) in unseen:
                    left, right = rng.choice(domains), rng.choice(domains)
                unseen.add((left, right))
            cases.append({"id": f"typed-{phase}-{i:02d}", "phase": phase,
                          "branches": [branch(a, left), branch(b, right)], "receipt_missing": missing})
    return cases


def make_challenge_cases():
    rng = random.Random(52637)
    cases = []
    unchanged = (("none", True, True), ("revision", True, True),
                 ("interface", False, True), ("revision", False, False))
    for j in range(16):
        names = rng.sample(("compositor", "snapshot", "buffer", "lookup", "broker", "sandbox"), 2)
        sides = []
        for slot, name in enumerate(names):
            change, tracked, restat = unchanged[(j + slot * 3) % len(unchanged)]
            sides.append({"name": name, "change": change, "track_header": tracked,
                          "restat": restat, "source_edit": False})
        missing = False
        if j % 2:
            active = sides[int(j % 3 == 0)]
            event = j // 2 % 4
            if event == 0:
                missing = True
            elif event == 1:
                active["source_edit"] = True
            elif event == 2:
                active.update(change="interface", track_header=True, restat=True)
            else:
                active.update(change="revision", track_header=True, restat=False)
        cases.append({"id": f"challenge-{j:02d}", "phase": "terminal", "branches": sides,
                      "receipt_missing": missing})
    rng.shuffle(cases)
    return cases


def facts(case):
    values = []
    for branch in case["branches"]:
        values.extend((branch["change"] != "none", branch["change"] == "interface",
                       branch["source_edit"], branch["track_header"], branch["restat"]))
    values.append(case["receipt_missing"])
    return values


def typed_context(case, tokenizer, bos):
    tokens = [bos]
    endpoints = []

    def append(text):
        tokens.extend(tokenizer.encode(text, add_special_tokens=False).ids)

    a, b = (branch["name"] for branch in case["branches"])
    append("Predict Ninja incremental work from the inspected environment.\n"
           f"receipt links {a}.o and {b}.o. Each .spec produces .h. "
           "Each .cc produces .o with an order-only dependency on its .h. "
           "Depfile header edges are recorded below.")
    observations = iter(facts(case))
    for name in (a, b):
        append(f"\nBranch {name}:")
        for field in FIELDS:
            append(f"\n{field}:" + (" Yes" if next(observations) else " No"))
            endpoints.append(len(tokens) - 1)
    append("\nReceipt missing:" + (" Yes" if next(observations) else " No"))
    endpoints.append(len(tokens) - 1)
    for question in (f"Run {a}.h generator?", f"Write {a}.h?", f"Compile {a}.o?",
                     f"Run {b}.h generator?", f"Write {b}.h?", f"Compile {b}.o?",
                     "Link receipt?"):
        append(f"\n{question} Answer Yes or No:")
        endpoints.append(len(tokens) - 1)
    return tokens, endpoints


def read(path):
    import json
    return json.loads(path.read_text())


def label_rows(directory, stage, cases):
    rows = read(directory / f"NINJA-{stage}.json")
    if [row["id"] for row in rows] != [case["id"] for case in cases]:
        raise ValueError("Trace and example IDs differ.")
    return np.asarray([[*row["labels"][:1], row["header_writes"][0], row["labels"][1],
                        row["labels"][2], row["header_writes"][1], *row["labels"][3:]]
                       for row in rows], dtype=np.int8)


def evaluate_expr(expr, features, operations):
    if isinstance(expr, int):
        return features[:, expr]
    op, *args = expr
    values = [evaluate_expr(arg, features, operations) for arg in args]
    return operations[op](*values)


def discover(inputs, expected, operations, depth=4):
    """Enumerate behavior-distinct trees in order of gate count."""
    levels = [[(index, inputs[:, index]) for index in range(inputs.shape[1])]]
    seen = {value.tobytes() for _, value in levels[0]}
    for node, value in levels[0]:
        if np.array_equal(expected, value):
            return node
    for size in range(1, depth + 1):
        level = []
        for name, fn in operations.items():
            if name == "not":
                candidates = (((expr,), (value,)) for expr, value in levels[size - 1])
            else:
                candidates = (((a, b), (x, y)) for i in range((size + 1) // 2)
                              for a, x in levels[i] for b, y in levels[size - 1 - i])
            for children, values in candidates:
                output = fn(*values)
                truth = output.tobytes()
                if truth in seen:
                    continue
                tree = [name, *children]
                if np.array_equal(expected, output):
                    return tree
                seen.add(truth)
                level.append((tree, output))
        levels.append(level)
    raise ValueError("No allowed construction satisfies the observed interface.")


OPS = {"and": np.logical_and, "or": np.logical_or, "not": np.logical_not}


def primitives(expr):
    if isinstance(expr, int):
        return set()
    return {expr[0]}.union(*(primitives(arg) for arg in expr[1:]))


def event_inputs(values, generated=None, written=None, stack=np.stack):
    # Input bindings follow the typed edges in the supplied build graph.
    spec, abi, source, tracked, restat = values.T
    if generated is None:
        return spec[:, None]
    if written is None:
        return stack((generated, abi, restat), axis=1)
    return stack((source, written, tracked), axis=1)


def fit_ports(states, outputs):
    # Bind all observations of a typed bit through the same acquired readout.
    # Use centered class means so observations from both branches share one map.
    left, right = (states[outputs == bit].mean(axis=0) for bit in (False, True))
    direction = right - left
    return direction, -0.5 * ((right + left) @ direction)


def load_capture(directory):
    cases = read(directory / "CASES.json")
    with np.load(directory / "ERGO.npz", allow_pickle=False) as data:
        tensors = {name: data[name] for name in data.files}
    if tensors["states"].shape[:2] != (len(cases), FACTS + 7):
        raise ValueError("Unexpected typed case capture shape.")
    return cases, tensors


def typed_states(tensors, mask):
    from learn import unit
    return unit(tensors["states"][mask, :FACTS])


def shape(directory):
    cases, tensors = load_capture(directory)
    acquisition = [case for case in cases if case["phase"] == "acquire"]
    growth = [case for case in cases if case["phase"] == "grow"]
    mask = np.asarray([case["phase"] == "acquire" for case in cases])
    shape_facts = np.asarray([facts(case) for case in acquisition], dtype=bool)
    states = typed_states(tensors, mask)
    direction, bias = fit_ports(states, shape_facts)
    teacher = label_rows(directory, "acquire", acquisition).astype(bool)
    branch_facts = np.concatenate((shape_facts[:, :5], shape_facts[:, 5:10]))
    observed = np.concatenate((teacher[:, :3], teacher[:, 3:6]))
    run, written, compiled = observed.T
    run_expression = discover(event_inputs(branch_facts), run, OPS)
    write_expression = discover(event_inputs(branch_facts, generated=run), written, OPS)
    compile_expression = discover(event_inputs(branch_facts, generated=run, written=written), compiled, OPS)

    library = {"generate": run_expression, "write": write_expression, "compile": compile_expression}
    retained_ops = set.union(*(primitives(expr) for expr in library.values()))
    growth_teacher = label_rows(directory, "grow", growth).astype(bool)
    growth_facts = np.asarray([facts(case) for case in growth], dtype=bool)
    # Supply ground-truth interface events during supervised growth. At
    # deployment these signals must be produced by the acquired constructions.
    feeds = np.column_stack((growth_teacher[:, COMPILE], growth_teacher[:, 3 + COMPILE], growth_facts[:, -1]))
    release = discover(feeds, growth_teacher[:, -1], {op: OPS[op] for op in OPS if op in retained_ops})
    adapter = directory / "ADAPTER.npz"
    np.savez(adapter, direction=direction, bias=bias)
    write_json(directory / "SEAL.json", {
        "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
        "capture_sha256": hashlib.sha256((directory / "ERGO.npz").read_bytes()).hexdigest(),
        "learner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases": {"acquire": len(acquisition), "grow": len(growth)},
        "observation_fields": list(FIELDS),
        "argument_order": {"generate": ["spec edited"], "write": ["generator ran", "ABI changed", "restat"],
                           "compile": ["source edited", "header written", "header in depfile"],
                           "release": ["compile A ran", "compile B ran", "receipt missing"]},
        "library": {**library, "release": release},
        "retained_operations": sorted(retained_ops),
        "terminal_feedback_used": False,
    })
    print(f"Acquired {library} and grew the release decision {release}")


def shape_challenge(source, directory):
    from learn import fit

    cases, tensors = load_capture(source)
    acquire = np.asarray([case["phase"] == "acquire" for case in cases])
    grow = np.asarray([case["phase"] == "grow" for case in cases])
    training = typed_states(tensors, acquire)
    validation = typed_states(tensors, grow)
    observed = np.asarray([facts(case) for case in cases], dtype=bool)
    choices = []
    for penalty in (0.01, 0.04, 0.12, 0.4, 1.2):
        direction, bias = fit(training.reshape(-1, training.shape[-1]),
                              2 * observed[acquire].ravel() - 1, penalty)
        errors = int(((validation @ direction + bias > 0) != observed[grow]).sum())
        choices.append((errors, penalty, direction, bias))
    errors, penalty, direction, bias = min(choices, key=lambda choice: choice[:2])
    original = read(source / "SEAL.json")
    if read(source / "CAPTURE.json")["identity"] != read(directory / "CAPTURE.json")["identity"]:
        raise ValueError("The balanced challenge must use the same Ergo checkpoint.")
    adapter = directory / "ADAPTER.npz"
    np.savez(adapter, direction=direction, bias=bias)
    write_json(directory / "SEAL.json", {
        **original,
        "source_seal_sha256": hashlib.sha256((source / "SEAL.json").read_bytes()).hexdigest(),
        "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
        "capture_sha256": hashlib.sha256((directory / "ERGO.npz").read_bytes()).hexdigest(),
        "learner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reader": "shared ridge readout of typed flags",
        "reader_penalty": penalty,
        "validation_input_errors": errors,
        "terminal_feedback_used": False,
    })
    print(f"Reused the event constructions and sealed the improved reader (validation errors: {errors}).")


def constructions(library, observations, realize, native=None, stack=np.stack, operations=OPS):
    acquired = []
    branches = (observations[:, :5], observations[:, 5:10])
    for i, ports in enumerate(branches):
        base = i * 3
        generated = realize(base + GEN, evaluate_expr(library["generate"], event_inputs(ports), operations))
        written = realize(base + WRITE, evaluate_expr(
            library["write"], event_inputs(ports, generated=generated, stack=stack), operations))
        compiled = realize(base + COMPILE, evaluate_expr(
            library["compile"], event_inputs(ports, generated=generated, written=written, stack=stack), operations))
        acquired.extend((generated, written, compiled))
    parents = acquired if native is None else native.T
    binding = stack((parents[COMPILE], parents[3 + COMPILE], observations[:, -1]), axis=1)
    release = realize(6, evaluate_expr(library["release"], binding, operations))
    return stack((*acquired, release), axis=1)


def predict(directory):
    import mlx.core as mx
    from learn import read_native

    cases, tensors = load_capture(directory)
    terminal = [case for case in cases if case["phase"] == "terminal"]
    mask = np.asarray([case["phase"] == "terminal" for case in cases])
    seal = read(directory / "SEAL.json")
    for name in ("ADAPTER.npz", "ERGO.npz"):
        tag = "adapter_sha256" if name.startswith("ADAPTER") else "capture_sha256"
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != seal[tag]:
            raise ValueError(f"{name} differs from the sealed artifact.")
    fact_states = mx.array(tensors["states"][mask, :FACTS])
    fact_states = fact_states / mx.maximum(mx.linalg.norm(fact_states, axis=-1, keepdims=True), 1e-8)
    with np.load(directory / "ADAPTER.npz", allow_pickle=False) as data:
        observed = fact_states @ mx.array(data["direction"]) + float(data["bias"]) > 0
    states, logits = (tensors[name][mask, FACTS:] for name in ("states", "logits"))
    if not np.allclose(read_native(tensors, states), logits, atol=2e-4, rtol=2e-5):
        raise ValueError("Replay of the unmodified typed states did not match the original output.")
    native = logits.argmax(axis=-1).astype(bool)
    device_states = mx.array(states)
    norm = mx.array(tensors["norm"])
    head = mx.array(tensors["head"])
    eps = float(tensors["eps"])
    direction = norm * (head[1] - head[0])
    dual = direction / (direction @ direction)

    # Map acquired Boolean primitives to threshold units in the MLX graph.
    # A consumer receives the output of the actual residual write and read.
    operations = {
        "and": lambda a, b: (a.astype(mx.float32) + b.astype(mx.float32)) > 1.5,
        "or": lambda a, b: (a.astype(mx.float32) + b.astype(mx.float32)) > 0.5,
        "not": mx.logical_not,
    }

    def realize(slot, bit):
        state = device_states[:, slot]
        margin = mx.where(bit, 6.0, -6.0)
        magnitude = mx.sqrt(mx.mean(mx.square(state), axis=-1) + eps)
        patch = (margin * magnitude - state @ direction)[:, None] * dual
        answer = mx.fast.rms_norm(state + patch, norm, eps).astype(mx.bfloat16).astype(mx.float32)
        values = answer @ head.T
        return values[:, 1] > values[:, 0]

    library = seal["library"]
    shaped = np.array(constructions(library, observed, realize, stack=mx.stack, operations=operations))
    no_growth = shaped.copy()
    no_growth[:, -1] = native[:, -1]
    no_acquired_parents = constructions(library, observed, realize, native=mx.array(native),
                                         stack=mx.stack, operations=operations)
    observed = np.array(observed)
    tokens = np.asarray([facts(case) for case in terminal], dtype=bool)
    raw_ports = constructions(library, tokens, lambda _slot, bit: bit)
    result = {
        "case_ids": [case["id"] for case in terminal],
        "decoded_observations": observed.tolist(),
        "input_observation_errors": int((observed != tokens).sum()),
        "outputs": {
            "native": native.tolist(),
            "acquisition_only": no_growth.tolist(),
            "acquisition_and_growth": shaped.tolist(),
            "replace_acquired_parents_with_native": no_acquired_parents.tolist(),
            "structured_inputs_without_ergo": raw_ports.tolist(),
        },
    }
    write_json(directory / "PREDICTIONS.json", result)
    return terminal, result


def evaluate(directory):
    terminal, result = predict(directory)
    expected = label_rows(directory, "terminal", terminal).astype(bool)
    trace = read(directory / "NINJA-terminal.json")
    job_slots = [GEN, COMPILE, 3 + GEN, 3 + COMPILE, 6]
    arms = {name: np.asarray(arm, dtype=bool) for name, arm in result["outputs"].items()}
    # The Ninja-assisted arm reconciles all five job decisions against the
    # command events and the two write decisions against output timestamps.
    arms["ninja_assisted"] = expected.copy()
    scores = {}
    for name, arm in arms.items():
        correct = arm == expected
        scores[name] = {
            "complete_plan": int(correct[:, job_slots].all(axis=1).sum()),
            "job_decisions": int(correct[:, job_slots].sum()),
            "intermediate_events": int(correct[:, :6].sum()),
            "release_target": int(correct[:, -1].sum()),
            "ninja_queries": len(trace) if name == "ninja_assisted" else 0,
        }
    before = arms["replace_acquired_parents_with_native"][:, -1]
    after = arms["acquisition_and_growth"][:, -1]
    write_json(directory / "RESULTS.json", {
        "cases": len(terminal), "jobs_per_case": len(job_slots),
        "observations": FACTS * len(terminal), "input_observation_errors": result["input_observation_errors"],
        "scores": scores, "release_decisions_changed_by_acquired_parents": int((before != after).sum()),
        "examples": [{"id": case["id"], "scenario": case, "trace": row["log"],
                      "labels": expected[i].tolist(),
                      "predictions": {name: arm[i].tolist() for name, arm in arms.items()}}
                     for i, (case, row) in enumerate(zip(terminal, trace))],
    })
    for name, score in scores.items():
        print(name, score)
