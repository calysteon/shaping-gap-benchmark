"""Verify every output from a streaming, model-free deployment."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from time import perf_counter


TASKS = ("add", "subtract", "running_xor")
MODES = ("normal", "left_out", "right_out")
WIDTH = 24
MASK = (1 << WIDTH) - 1


def expected(task, a, b):
    if task == "add":
        return (a + b) & MASK
    if task == "subtract":
        return (a - b) & MASK
    result = a ^ b
    for shift in (1, 2, 4, 8, 16):
        result ^= result << shift
    return result & MASK


def cases(seed, count):
    rng = random.Random(seed)
    for index in range(count):
        yield {
            "task": TASKS[index % len(TASKS)],
            "mode": MODES[(index // len(TASKS)) % len(MODES)],
            "a": rng.randrange(MASK + 1), "b": rng.randrange(MASK + 1),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--circuit", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=11_440_461)
    parser.add_argument("--fold", help="Reproduce an audit of one terminal fold without a promotion map")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive.")
    tool = Path(__file__).with_name("prime_folds.py")
    checked, mismatches, selected = 0, 0, set()
    rejected = 0
    by_condition = {f"{task}/{mode}": {"cases": 0, "mismatches": 0} for task in TASKS for mode in MODES}
    examples = []
    with tempfile.TemporaryFile(mode="w+t") as requests, tempfile.TemporaryDirectory() as working_directory:
        for case in cases(args.seed, args.count):
            print(json.dumps(case), file=requests)
        requests.seek(0)
        start = perf_counter()
        command = [
            sys.executable, str(tool), "deploy", "--circuit", str(args.circuit.resolve()),
            "--run", str(args.run.resolve()), "--batch", "256",
        ]
        if args.fold:
            command.extend(["--fold", args.fold])
        with subprocess.Popen(
            command, stdin=requests, stdout=subprocess.PIPE, text=True, cwd=working_directory,
        ) as child:
            for case, line in zip(cases(args.seed, args.count), child.stdout):
                reply = json.loads(line)
                target = expected(case["task"], case["a"], case["b"])
                if "fold" in reply:
                    selected.add(reply["fold"])
                else:
                    rejected += 1
                checked += 1
                bucket = by_condition[f"{case['task']}/{case['mode']}"]
                bucket["cases"] += 1
                if reply.get("result") != target:
                    mismatches += 1
                    bucket["mismatches"] += 1
                    if len(examples) < 20:
                        examples.append({**case, "expected": target, "observed": reply.get("result")})
            if checked != args.count or child.stdout.readline() or child.wait():
                raise ValueError("Deployment failed or returned the wrong number of replies.")
        elapsed = perf_counter() - start
    evidence = {"seed": args.seed, "requested": args.count, "verified_replies": checked,
                "exact_replies": checked - mismatches, "mismatches": mismatches,
                "first_mismatches": examples, "by_condition": by_condition, "fold_ids": sorted(selected),
                "seconds_including_startup_and_certificate_replay": elapsed}
    if rejected:
        evidence["rejected"] = rejected
    with args.output.open("x") as stream:
        json.dump(evidence, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps({k: evidence[k] for k in ("verified_replies", "exact_replies", "mismatches")}))


if __name__ == "__main__":
    main()
