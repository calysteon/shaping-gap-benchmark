"""Verify the public archive without model weights or an inference runtime."""

import hashlib
from pathlib import Path

import numpy as np

from audit import plan, training_tables
from structured import OPS, discover, evaluate_expr, label_rows, primitives, read


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
JOBS = [0, 2, 3, 5, 6]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest():
    manifest = read(HERE / "MANIFEST.json")["files_sha256"]
    actual = {path.relative_to(HERE).as_posix() for path in HERE.rglob("*")
              if path.is_file() and "__pycache__" not in path.parts and path.name != "MANIFEST.json"}
    require(set(manifest) <= actual, "Manifest entries missing")
    for name, digest in manifest.items():
        require(sha(HERE / name) == digest, f"Artifact digest differs: {name}")
    return len(manifest)


def verify_stages():
    counts = {}
    score_records = {}
    evidence = read(DATA / "EVIDENCE.json")["stages"]
    for stage in evidence:
        name = stage["artifact_directory"]
        folder = DATA / name
        result = read(folder / "RESULTS.json")
        cases = read(folder / "CASES.json")
        trace = read(folder / "NINJA-terminal.json")
        if name == "final-feedback":
            records = result["evaluated"]
            expected = np.array([row["labels"] for row in trace])
            documented = np.array([row["expected"] for row in records])
            job_slots = list(range(5))
        else:
            records = result["examples"]
            expected = label_rows(folder, "terminal", [case for case in cases if case["phase"] == "terminal"])
            documented = np.array([row["labels"] for row in records])
            job_slots = JOBS
            require(all(row["trace"] == seen["log"] for row, seen in zip(records, trace)),
                    f"Ninja traces differ: {name}")
        require([row["id"] for row in records] == [row["id"] for row in trace],
                f"Case IDs differ: {name}")
        require(np.array_equal(expected, documented), f"Labels differ: {name}")
        require(read(folder / "SEAL.json") == stage["seal"], f"Historical seal differs: {name}")
        require(stage["result"]["scores"] == result["scores"], f"Score summary differs: {name}")
        for arm, scores in result["scores"].items():
            predicted = np.array([row["predictions"][arm] for row in records])
            correct = predicted == expected
            require(int(correct[:, job_slots].all(axis=1).sum()) == scores["complete_plan"],
                    f"Complete plan count differs: {name}/{arm}")
            require(int(correct[:, job_slots].sum()) == scores["job_decisions"],
                    f"Job decision count differs: {name}/{arm}")
            require(int(correct[:, -1].sum()) == scores["release_target"],
                    f"Release decision count differs: {name}/{arm}")
            if name == "final-feedback":
                require(int(correct[:, :4].sum()) == scores["upstream_jobs"],
                        f"Upstream job count differs: {name}/{arm}")
            else:
                require(int(correct[:, :6].sum()) == scores["intermediate_events"],
                        f"Intermediate event count differs: {name}/{arm}")
        counts[name] = len(expected)
        score_records[name] = len(expected) * len(result["scores"])
    return counts, score_records


def verify_audit():
    source = DATA / "intermediate"
    library = read(source / "SEAL.json")["library"]
    require(read(DATA / "balanced" / "SEAL.json")["source_seal_sha256"] == sha(source / "SEAL.json"),
            "Balanced seal has a different predecessor")
    tables, coverage = training_tables(source)
    require(coverage == 24, "Acquisition leaf coverage differs")
    for event, table in tables.items():
        inputs = np.array(list(table), dtype=bool)
        outputs = np.array(list(table.values()), dtype=bool)
        if event == "release":
            available = set.union(*(primitives(library[key]) for key in ("generate", "write", "compile")))
            allowed = {key: op for key, op in OPS.items() if key in available}
        else:
            allowed = OPS
        require(discover(inputs, outputs, allowed) == library[event], f"Could not reconstruct {event}")

    def learned(event, values):
        return bool(evaluate_expr(library[event], np.array([values]), OPS)[0])

    def lookup(event, values):
        return tables[event][tuple(values)]

    audit = read(DATA / "AUDIT.json")
    require(audit["source_seal_sha256"] == sha(source / "SEAL.json"), "Audit source seal differs")
    require(audit["library"] == library, "Audit library differs")
    previous = {row["case"]["id"]: row for row in audit["cases"]}
    matches = misses = 0
    for row in audit["cases"]:
        for arm, fn in (("sealed_rules", learned), ("trace_lookup", lookup)):
            require(plan(row["case"], fn) == row[arm], f"Could not reproduce {arm} on {row['case']['id']}")
        pair = row["case"].get("paired_with")
        if pair:
            require(row["sealed_rules"] == previous[pair]["sealed_rules"], f"Paired inputs differ: {pair}")
            require(row["actual"] != previous[pair]["actual"], f"Paired outputs agree: {pair}")
            require(row["sealed_rules"] != row["actual"], f"Paired omission unexpectedly predicted: {pair}")
            misses += 1
        else:
            require(row["sealed_rules"] == row["trace_lookup"] == row["actual"],
                    f"Audit plan mismatch: {row['case']['id']}")
            matches += 1
    return matches, misses


if __name__ == "__main__":
    manifest_files = verify_manifest()
    cases, decisions = verify_stages()
    successes, paired = verify_audit()
    print(f"Verified {manifest_files} files, {sum(cases.values())} historical scenarios, "
          f"{sum(decisions.values())} scenario/control records, all four acquired rules, "
          f"{successes} exact new-graph cases and {paired} paired interface failures.")
