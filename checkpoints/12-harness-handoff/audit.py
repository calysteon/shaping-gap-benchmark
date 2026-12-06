"""Audit trace coverage and replay sealed event rules on new Ninja graphs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
from pathlib import Path
import subprocess

import numpy as np

from structured import OPS, evaluate_expr, facts, label_rows, read
from study import execute_ninja, write_json


GRAPHS = {
    "chain": {"core": ["a.o", "b.o"], "receipt": ["core", "c.o"]},
    "balanced": {"core": ["a.o", "b.o"], "ui": ["c.o", "d.o"], "receipt": ["core", "ui"]},
    "shared": {"core": ["a.o", "b.o"], "ui": ["b.o", "c.o"], "receipt": ["core", "ui"]},
}

CHANGES = (
    ("clean", {}, []),
    ("restat", {"change": "revision"}, []),
    ("source-edit", {"source_edit": True}, []),
    ("tracked-abi-edit", {"change": "interface"}, []),
    ("untracked-abi-edit", {"change": "interface", "track_header": False}, []),
    ("generator-rewrites", {"change": "revision", "restat": False}, []),
    ("intermediate-missing", {}, ["core"]),
    ("release-missing", {}, ["receipt"]),
)


def audit_cases():
    rows = []
    for graph, joins in GRAPHS.items():
        names = sorted({name[:-2] for inputs in joins.values() for name in inputs if name.endswith(".o")})
        for i, (scenario, changes, missing) in enumerate(CHANGES):
            branches = [{"name": name, "change": "none", "track_header": True,
                         "restat": True, "source_edit": False} for name in names]
            branches[i % len(branches)].update(changes)
            row = {"id": f"{graph}-{scenario}", "branches": branches, "joins": joins,
                   "receipt_missing": "receipt" in missing, "missing_joins": missing}
            rows.append(row)
            if scenario == "clean":
                for extra in ("rewrite-recipe", "delete-object"):
                    paired = {**copy.deepcopy(row), "id": f"{graph}-{extra}",
                              "paired_with": row["id"], "extra_change": extra}
                    rows.append(paired)
    return rows


def trace_table(inputs, outputs):
    table = {}
    for terms, result in zip(inputs, outputs):
        key = tuple(int(value) for value in terms)
        result = bool(result)
        if key in table and table[key] != result:
            raise ValueError(f"Conflicting trace labels for {key}")
        table[key] = result
    return table


def training_tables(source):
    cases = read(source / "CASES.json")
    acquired = [case for case in cases if case["phase"] == "acquire"]
    grown = [case for case in cases if case["phase"] == "grow"]
    observations = np.asarray([facts(case) for case in acquired], dtype=bool)
    base = np.concatenate((observations[:, :5], observations[:, 5:10]))
    truth = label_rows(source, "acquire", acquired)
    generated, written, compiled = np.concatenate((truth[:, :3], truth[:, 3:6])).T
    growth = label_rows(source, "grow", grown)
    return {
        "generate": trace_table(base[:, :1], generated),
        "write": trace_table(zip(generated, base[:, 1], base[:, 4]), written),
        "compile": trace_table(zip(base[:, 2], written, base[:, 3]), compiled),
        "release": trace_table(zip(growth[:, 2], growth[:, 5],
                                   (case["receipt_missing"] for case in grown)), growth[:, -1]),
    }, len({tuple(row.tolist()) for row in base})


def plan(case, evaluator):
    jobs, headers = {}, {}
    for branch in case["branches"]:
        name = branch["name"]
        spec = branch["change"] != "none"
        abi = branch["change"] == "interface"
        generated = evaluator("generate", (spec,))
        written = evaluator("write", (generated, abi, branch["restat"]))
        compiled = evaluator("compile", (branch["source_edit"], written, branch["track_header"]))
        jobs[f"{name}.h"], jobs[f"{name}.o"] = generated, compiled
        headers[f"{name}.h"] = written
    for target, parents in case["joins"].items():
        left, right = parents
        jobs[target] = evaluator("release", (jobs[left], jobs[right], target in case["missing_joins"]))
    return {"jobs": jobs, "headers_written": headers}


def perturb(case):
    def apply(root):
        mode = case.get("extra_change")
        if mode == "delete-object":
            (root / "a.o").unlink()
        if mode == "rewrite-recipe":
            manifest = root / "build.ninja"
            lines = manifest.read_text().splitlines()
            revised = [line.replace("  command = ", "  command = env AUDIT_RECIPE=2 ", 1)
                       if "worker.py compile " in line else line for line in lines]
            manifest.write_text("\n".join(revised) + "\n")
    return apply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Original intermediate-event run")
    parser.add_argument("--challenge", required=True, type=Path, help="Original balanced challenge run")
    parser.add_argument("--ninja", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    source_seal = args.source / "SEAL.json"
    challenge_seal = read(args.challenge / "SEAL.json")
    source_digest = hashlib.sha256(source_seal.read_bytes()).hexdigest()
    library = read(source_seal)["library"]
    if challenge_seal["source_seal_sha256"] != source_digest or challenge_seal["library"] != library:
        raise ValueError("Challenge must reference the sealed original rule library.")
    tables, leaf_coverage = training_tables(args.source)

    def rule(event, values):
        return bool(evaluate_expr(library[event], np.asarray([values]), OPS)[0])

    def lookup(event, values):
        return tables[event][tuple(int(value) for value in values)]

    old_challenge = read(args.challenge / "RESULTS.json")
    original_table_matches = 0
    for row in old_challenge["examples"]:
        case = row["scenario"]
        original = {**case, "joins": {"receipt": [branch["name"] + ".o" for branch in case["branches"]]},
                    "missing_joins": ["receipt"] if case["receipt_missing"] else []}
        planned = plan(original, lookup)
        first, second = [branch["name"] for branch in case["branches"]]
        j, h = planned["jobs"], planned["headers_written"]
        predicted = [j[first + ".h"], h[first + ".h"], j[first + ".o"],
                     j[second + ".h"], h[second + ".h"], j[second + ".o"], j["receipt"]]
        original_table_matches += predicted == row["labels"]

    cases = audit_cases()
    predictions = [{"case": case, "sealed_rules": plan(case, rule), "trace_lookup": plan(case, lookup)}
                   for case in cases]
    write_json(args.out / "PREDICTIONS.json", {
        "source_seal_sha256": source_digest, "library": library, "predictions": predictions})
    with ThreadPoolExecutor(max_workers=4) as executor:
        observed = list(executor.map(
            lambda case: execute_ninja(args.ninja.resolve(), case, perturb(case), dry_run=True), cases))

    by_id = {row["id"]: row for row in observed}
    details = []
    for result, trace in zip(predictions, observed):
        case = result["case"]
        actual = {"jobs": dict(zip(trace["targets"], map(bool, trace["labels"]))),
                  "headers_written": dict(zip(trace["targets"][:2 * len(case["branches"]):2],
                                              map(bool, trace["header_writes"])))}
        dry_jobs = {target: target in trace["dry_jobs"] for target in trace["targets"]}
        details.append({**result, "actual": actual,
                        "sealed_rules_exact": result["sealed_rules"] == actual,
                        "trace_lookup_exact": result["trace_lookup"] == actual,
                        "ninja_dry_run_jobs_exact": dry_jobs == actual["jobs"],
                        "dry_run_job_log": trace["dry_log"],
                        "observed_job_log": trace["log"]})
        if "paired_with" in case:
            quiet = by_id[case["paired_with"]]
            if trace["labels"] == quiet["labels"]:
                raise ValueError(f"Perturbation failed to separate the paired cases: {case['id']}")
    covered = [row for row in details if "extra_change" not in row["case"]]
    outside = [row for row in details if "extra_change" in row["case"]]
    evidence = {
        "ninja_version": subprocess.check_output([str(args.ninja.resolve()), "--version"], text=True).strip(),
        "source_seal_sha256": source_digest,
        "library": library,
        "observed_distinct_leaf_vectors_of_24_reachable": leaf_coverage,
        "distinct_training_input_rows_by_interface": {event: len(table) for event, table in tables.items()},
        "trace_lookup_exact_original_balanced_challenge": original_table_matches,
        "original_balanced_challenge_cases": len(old_challenge["examples"]),
        "known_input_scope": {"cases": len(covered), "new_topologies": list(GRAPHS),
                              "sealed_rules_exact": sum(row["sealed_rules_exact"] for row in covered),
                              "trace_lookup_exact": sum(row["trace_lookup_exact"] for row in covered),
                              "ninja_dry_run_jobs_exact": sum(row["ninja_dry_run_jobs_exact"] for row in covered)},
        "omitted_state_scope": {"cases": len(outside),
                                "sealed_rules_exact": sum(row["sealed_rules_exact"] for row in outside),
                                "ninja_dry_run_jobs_exact": sum(row["ninja_dry_run_jobs_exact"] for row in outside)},
        "cases": details,
    }
    write_json(args.out / "RESULTS.json", evidence)
    print({key: val for key, val in evidence.items() if key != "cases"})


if __name__ == "__main__":
    main()
