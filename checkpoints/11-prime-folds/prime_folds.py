"""Discover, seal, replay, and deploy primitive schedules on a frozen circuit."""
import argparse
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


TASKS = ("add", "subtract", "running_xor")
MODES = ("normal", "left_out", "right_out")
PROMOTION = {"seed": 11_540_557, "cases": 8192}
MAPS = ("enter", "enter_bias", "write", "write_bias", "reenter", "reenter_bias", "read", "read_bias")
PLAN = {
    "schema": 1, "width": 24, "screen_seed": 11_140_121, "screen_cases": 8,
    "protection_seed": 11_240_239, "protection_cases": 48,
    "terminal_seed": 11_340_353, "terminal_cases": 256,
    "faults": {"left_out": [8, 12, 0], "right_out": [12, 16, 1]},
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def primitive_cycles(length):
    """Generate primitive binary necklaces by extending a periodic prefix."""
    if length < 1:
        raise ValueError("Cycle length must be positive.")
    word = [0] * (length + 1)

    def extend(i, period):
        if i > length:
            if period == length:
                yield "".join("LR"[bit] for bit in word[1:])
            return
        previous = word[i - period]
        word[i] = previous
        yield from extend(i + 1, period)
        if previous == 0:
            word[i] = 1
            yield from extend(i + 1, i)

    yield from extend(1, 1)


def primitive_count(length):
    """Count by subtracting all proper period divisors."""
    counts = [0]
    for n in range(1, length + 1):
        counts.append((2**n - sum(d * counts[d] for d in range(1, n) if n % d == 0)) // n)
    return counts[length]


def check_product(counts):
    """Expand the primitive-cycle Euler product to the searched degree."""
    degree = max(counts)
    coefficients = [1] + [0] * degree
    for period, count in counts.items():
        for _ in range(count):
            for power in range(period, degree + 1):
                coefficients[power] += coefficients[power - period]
    if coefficients != [2**power for power in range(degree + 1)]:
        raise ValueError("The primitive counts failed the Euler-product cross-check.")
    return coefficients


def check_record(record):
    word, phase = record["cycle"], record["phase"]
    if not isinstance(word, str) or not word or set(word) != {"L", "R"} or not isinstance(phase, int) or not 0 <= phase < len(word):
        raise ValueError("A deployed schedule needs a mixed binary cycle and a valid phase.")
    rotations = [word[i:] + word[:i] for i in range(len(word))]
    if word != min(rotations) or len(set(rotations)) != len(word):
        raise ValueError("A deployed cycle must be canonical and primitive.")


def modes_for(records, width, fault=None):
    modes = np.array([
        ["LR".index(word[(phase + i) % len(word)]) for i in range(width)] for word, phase in records
    ], dtype=np.int8)
    if fault is not None:
        start, stop, unavailable = fault
        modes[:, start:stop] = 1 - unavailable
    return modes


def observations(a, b, task, width):
    bit = np.arange(width)[:, None]
    x, y = (a >> bit) & 1, (b >> bit) & 1
    tag = np.full_like(x, (-1, 1, 0)[task])
    if task == 2:
        expected = np.bitwise_xor.accumulate(x ^ y, axis=0)
    else:
        integer = a + b if task == 0 else a - b
        expected = (integer >> bit) & 1
    return np.stack([2 * x - 1, 2 * y - 1, tag], axis=-1).astype(np.float32), expected.astype(bool)


def panel(plan, category, task):
    rng = np.random.default_rng(plan[f"{category}_seed"] + task * 7919)
    a, b = rng.integers(0, 1 << plan["width"], size=(2, plan[f"{category}_cases"]))
    return observations(a, b, task, plan["width"])


def affine(values, weights, offset):
    result = values.reshape(-1, values.shape[-1]) @ weights + offset
    return result.reshape(*values.shape[:-1], weights.shape[-1])


@dataclass(frozen=True)
class Route:
    rows: np.ndarray
    norm: np.ndarray
    scales: np.ndarray
    offsets: np.ndarray
    enter: np.ndarray
    enter_bias: np.ndarray
    write: np.ndarray
    write_bias: np.ndarray
    reenter: np.ndarray
    reenter_bias: np.ndarray
    read: np.ndarray
    read_bias: np.ndarray
    bridge: np.ndarray
    bridge_bias: np.ndarray

    def response(self, x):
        values = affine(x, self.rows.T, 0)
        return np.square(np.maximum(values, 0)) / self.norm * self.scales + self.offsets

    def step(self, symbols, state):
        entered = np.tanh(affine(np.concatenate([symbols, state], axis=-1), self.enter, self.enter_bias))
        state = np.tanh(affine(self.response(entered), self.write, self.write_bias))
        entered = np.tanh(affine(np.concatenate([symbols, state], axis=-1), self.reenter, self.reenter_bias))
        logits = (self.response(entered) * self.read).sum(axis=-1) + self.read_bias
        return state, logits


class Circuit:
    def __init__(self, path):
        self.sha256 = file_digest(path)
        with np.load(path, allow_pickle=False) as data:
            bank = data["bank"]
            self.byte_count = sum(data[key].nbytes for key in data.files if key not in ("seed", "test_seed"))
            self.tasks = []
            for task in range(len(TASKS)):
                routes = []
                for lane in range(2):
                    rows = bank[data[f"slots{lane}"]]
                    norm = np.maximum(np.square(rows).sum(axis=1), 1e-6)
                    routes.append(Route(
                        rows, norm, data[f"scale{lane}"], data[f"offset{lane}"],
                        *(data[f"task{task}_route{lane}_{key}"] for key in MAPS),
                        data[f"task{task}_bridge{lane}"], data[f"task{task}_bias{lane}"],
                    ))
                self.tasks.append(routes)

    def predict(self, inputs, task, schedule):
        """Batch multiple schedules while executing only the selected path."""
        route_count, width = schedule.shape
        if inputs.shape[0] != width:
            raise ValueError("The schedule and input must have the same width.")
        cases = inputs.shape[1]
        routes = self.tasks[task]
        state = np.zeros((route_count, cases, routes[0].write.shape[1]), dtype=np.float32)
        prediction = np.empty((route_count, width, cases), dtype=bool)
        for index, symbol in enumerate(inputs):
            for lane, route in enumerate(routes):
                active = np.flatnonzero(schedule[:, index] == lane)
                if active.size == 0:
                    continue
                selected = state[active]
                if index:
                    change = schedule[active, index - 1] != lane
                    selected[change] = np.tanh(affine(selected[change], route.bridge, route.bridge_bias))
                repeated = np.broadcast_to(symbol, (len(active), *symbol.shape))
                state[active], values = route.step(repeated, selected)
                prediction[active, index] = values >= 0
        return prediction


def batches(values, count):
    source = iter(values)
    while batch := list(itertools.islice(source, count)):
        yield batch


def scores(circuit, records, plan, category, modes):
    table = np.empty((len(records), len(TASKS) * len(modes)), dtype=np.int64)
    column = 0
    for mode in modes:
        schedule = modes_for(records, plan["width"], plan["faults"].get(mode))
        for task in range(len(TASKS)):
            inputs, expected = panel(plan, category, task)
            answers = circuit.predict(inputs, task, schedule)
            table[:, column] = (answers == expected).all(axis=1).sum(axis=1)
            column += 1
    return table


def report_counts(row):
    return {mode: {task: int(row[i * len(TASKS) + j]) for j, task in enumerate(TASKS)}
            for i, mode in enumerate(MODES)}


def search(circuit, plan):
    counts, report, qualified = {}, [], []
    sample_phases = 0
    tested_full_phases = 0
    for length in range(1, plan["max_period"] + 1):
        count = 0
        winners = []
        for batch in batches(primitive_cycles(length), plan["batch"]):
            count += len(batch)
            mixed = [word for word in batch if set(word) == {"L", "R"}]
            if not mixed:
                continue
            trials = [(word, phase) for word in mixed for phase in (0, length // 2)]
            sample_phases += len(trials)
            bits = scores(circuit, trials, plan, "screen", ("normal",))
            for index, word in enumerate(mixed):
                rows = bits[2 * index:2 * index + 2]
                grade = max((int(row.min()), int(row.sum())) for row in rows)
                winners.append((grade, word))
            winners.sort(key=lambda row: (-row[0][0], -row[0][1], row[1]))
            del winners[plan["shortlist"]:]
        counts[length] = count
        if count != primitive_count(length):
            raise ValueError(f"Incorrect primitive count at period {length}.")
        trials = [(word, phase) for _, word in winners for phase in range(length)]
        tested_full_phases += len(trials)
        candidates = []
        for batch in batches(trials, plan["batch"]):
            bits = scores(circuit, batch, plan, "protection", MODES)
            for (word, phase), row in zip(batch, bits):
                if np.all(row == plan["protection_cases"]):
                    candidates.append({"cycle": word, "phase": phase, "protection": report_counts(row)})
        # One sealed phase per distinct primitive cycle. Every screened
        # finalist phase was examined before choosing the lowest passing phase.
        unique = {}
        for candidate in candidates:
            unique.setdefault(candidate["cycle"], candidate)
        qualified.extend(unique.values())
        report.append({
            "period": length, "primitive_cycles": count, "shortlisted_cycles": len(winners),
            "tested_finalist_phases": len(trials), "passing_phases": len(candidates), "passing_cycles": len(unique),
        })
        print(json.dumps(report[-1]), flush=True)
    return qualified, {
        "search_by_period": report, "euler_product_coefficients": check_product(counts),
        "primitive_cycles": sum(counts.values()), "screened_phases": sample_phases,
        "finalist_phases": tested_full_phases,
    }


def fold_id(circuit_sha256, record):
    return digest({"circuit_sha256": circuit_sha256, "cycle": record["cycle"], "phase": record["phase"]})


def mine(args):
    start = perf_counter()
    circuit = Circuit(args.circuit)
    plan = {**PLAN, "max_period": args.max_period, "shortlist": args.shortlist, "batch": args.batch}
    args.out.mkdir()
    write(args.out / "PLAN.json", plan)
    qualified, report = search(circuit, plan)
    report.update({
        "circuit_bytes": circuit.byte_count, "circuit_sha256": circuit.sha256, "seconds": perf_counter() - start,
        "screen_sequence_replays": report["screened_phases"] * len(TASKS) * plan["screen_cases"],
        "protection_sequence_replays": report["finalist_phases"] * len(TASKS) * len(MODES) * plan["protection_cases"],
    })
    write(args.out / "SEARCH.json", report)
    program = {
        "plan": plan, "plan_sha256": file_digest(args.out / "PLAN.json"),
        "search_sha256": file_digest(args.out / "SEARCH.json"), "circuit_sha256": circuit.sha256,
        "retained": [{**record, "id": fold_id(circuit.sha256, record)} for record in qualified],
    }
    write(args.out / "SEAL.json", {"sha256": digest(program), "payload": program})


def read_seal(run, circuit):
    seal = json.loads((run / "SEAL.json").read_text())
    p = seal["payload"]
    if digest(p) != seal["sha256"] or circuit.sha256 != p["circuit_sha256"]:
        raise ValueError("The seal or circuit identity failed verification.")
    for file, key in (("PLAN.json", "plan_sha256"), ("SEARCH.json", "search_sha256")):
        if file_digest(run / file) != p[key]:
            raise ValueError(f"{file} failed verification.")
    plan = p["plan"]
    if plan != json.loads((run / "PLAN.json").read_text()) or any(plan.get(key) != value for key, value in PLAN.items()):
        raise ValueError("The seal does not use the declared checkpoint evaluation protocol.")
    ids = set()
    for retained in p["retained"]:
        check_record(retained)
        if retained["id"] != fold_id(circuit.sha256, retained) or retained["id"] in ids:
            raise ValueError("Invalid or duplicate fold identity.")
        ids.add(retained["id"])
    return seal


def terminal(circuit, seal, batch):
    p = seal["payload"]
    results = []
    for batch_of_folds in batches(p["retained"], batch):
        records = [(item["cycle"], item["phase"]) for item in batch_of_folds]
        protection = scores(circuit, records, p["plan"], "protection", MODES)
        terminal_scores = scores(circuit, records, p["plan"], "terminal", MODES)
        for item, old, fresh in zip(batch_of_folds, protection, terminal_scores):
            if report_counts(old) != item["protection"] or np.any(old != p["plan"]["protection_cases"]):
                raise ValueError(f"Protection replay mismatch for {item['id']}.")
            results.append({"id": item["id"], "terminal": report_counts(fresh),
                            "passes": bool(np.all(fresh == p["plan"]["terminal_cases"]))})
    return {"seal_sha256": seal["sha256"], "results": results}


def assess(args):
    circuit = Circuit(args.circuit)
    seal = read_seal(args.run, circuit)
    measured = terminal(circuit, seal, args.batch)
    path = args.run / "TERMINAL.json"
    if args.command == "assess":
        write(path, measured)
    elif measured != json.loads(path.read_text()):
        raise ValueError("Terminal replay disagrees with the recorded results.")
    elif (args.run / "PROMOTION.json").exists():
        read_promotion(args.run, circuit, seal, measured, args.batch)
    print(json.dumps({"folds": len(measured["results"]), "passed": sum(r["passes"] for r in measured["results"])}))


def terminal_passes(seal, validation):
    passing = {record["id"] for record in validation["results"] if record["passes"]}
    return [item for item in seal["payload"]["retained"] if item["id"] in passing]


def promotion(circuit, seal, validation, panel_spec, batch):
    candidates = [dict(item, kind="mixed") for item in terminal_passes(seal, validation)]
    for lane in ("L", "R"):
        baseline = {"cycle": lane, "phase": 0}
        candidates.append({**baseline, "kind": "one_path", "id": fold_id(circuit.sha256, baseline)})
    plan = {**seal["payload"]["plan"],
            "promotion_seed": panel_spec["seed"], "promotion_cases": panel_spec["cases"]}
    policy, measured = {}, []
    for group in batches(candidates, batch):
        records = [(item["cycle"], item["phase"]) for item in group]
        results = scores(circuit, records, plan, "promotion", MODES)
        for item, row in zip(group, results):
            measured.append({**item, "cases_passed": report_counts(row)})
    for mode in MODES:
        excluded = plan["faults"].get(mode)
        policy[mode] = {}
        for task in TASKS:
            passing = [
                item for item in measured if item["cases_passed"][mode][task] == panel_spec["cases"]
                and (item["kind"] == "mixed" or not excluded or "LR".index(item["cycle"]) != excluded[2])
            ]
            if passing:
                winner = min(passing, key=lambda r: (r["kind"] != "mixed", len(r["cycle"]), r["cycle"], r["phase"]))
                policy[mode][task] = winner["id"]
    return {"seal_sha256": seal["sha256"], "panel": panel_spec, "candidates": measured, "policy": policy}


def read_promotion(run, circuit, seal, validation, batch):
    saved = json.loads((run / "PROMOTION.json").read_text())
    measured = promotion(circuit, seal, validation, PROMOTION, batch)
    if saved != {"sha256": digest(measured), "payload": measured}:
        raise ValueError("Promotion replay disagrees with the recorded policy.")
    return measured


def checked_terminal(run, circuit, seal, batch):
    evaluated = json.loads((run / "TERMINAL.json").read_text())
    validation = terminal(circuit, seal, batch)
    if evaluated != validation:
        raise ValueError("The deployment requires a replayable terminal validation.")
    return validation


def promote(args):
    circuit = Circuit(args.circuit)
    seal = read_seal(args.run, circuit)
    validation = checked_terminal(args.run, circuit, seal, args.batch)
    measured = promotion(circuit, seal, validation, PROMOTION, args.batch)
    write(args.run / "PROMOTION.json", {"sha256": digest(measured), "payload": measured})
    print(json.dumps(measured["policy"]))


def deploy(args):
    circuit = Circuit(args.circuit)
    seal = read_seal(args.run, circuit)
    validation = checked_terminal(args.run, circuit, seal, args.batch)
    if args.fold:
        records = {item["id"]: item for item in terminal_passes(seal, validation)}
        if args.fold not in records:
            raise ValueError("No matching fold passed terminal validation.")
        policy = {mode: {task: args.fold for task in TASKS} for mode in MODES}
    else:
        approved = read_promotion(args.run, circuit, seal, validation, args.batch)
        records = {item["id"]: item for item in approved["candidates"]}
        policy = approved["policy"]
    plan = seal["payload"]["plan"]
    for lines in batches(sys.stdin, args.batch):
        requests = [json.loads(line) for line in lines]
        grouped = {}
        limit = 1 << plan["width"]
        for index, request in enumerate(requests):
            task, mode = request["task"], request.get("mode", "normal")
            if task not in TASKS or mode not in MODES or any(
                type(request[key]) is not int or not 0 <= request[key] < limit for key in ("a", "b")
            ):
                raise ValueError("Requests must use a supported task, fault mode, and unsigned 24-bit operands.")
            grouped.setdefault((task, mode), []).append(index)
        replies = [None] * len(requests)
        for (task, mode), indices in grouped.items():
            selected = policy[mode].get(task)
            if selected is None:
                for index in indices:
                    replies[index] = {"error": "no promoted fold for this task and fault mode"}
                continue
            record = records[selected]
            task_index = TASKS.index(task)
            a, b = [np.array([requests[index][key] for index in indices], dtype=np.int64) for key in ("a", "b")]
            inputs, _ = observations(a, b, task_index, plan["width"])
            schedule = modes_for([(record["cycle"], record["phase"])], plan["width"], plan["faults"].get(mode))
            predicted = circuit.predict(inputs, task_index, schedule)[0]
            values = (predicted.astype(np.int64) << np.arange(plan["width"])[:, None]).sum(0)
            for index, value in zip(indices, values):
                replies[index] = {"result": int(value), "fold": record["id"]}
        for reply in replies:
            print(json.dumps(reply), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    miner = commands.add_parser("mine", help="Search and seal without evaluating the terminal panel")
    miner.add_argument("--out", type=Path, required=True)
    miner.add_argument("--max-period", type=int, default=18)
    miner.add_argument("--shortlist", type=int, default=8)
    for name in ("assess", "verify", "promote", "deploy"):
        command = commands.add_parser(name)
        command.add_argument("--run", type=Path, required=True)
        if name == "deploy":
            command.add_argument("--fold", help="Replay one terminal-verified fold without the promotion map")
    for command in commands.choices.values():
        command.add_argument("--circuit", type=Path, required=True)
        command.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive.")
    if args.command == "mine":
        if not 2 <= args.max_period <= 24 or args.shortlist < 1:
            parser.error("Use a maximum period from 2 to 24 and a positive shortlist.")
        mine(args)
    elif args.command == "deploy":
        deploy(args)
    elif args.command == "promote":
        promote(args)
    else:
        assess(args)


if __name__ == "__main__":
    main()
