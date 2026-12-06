"""Acquire an incremental-build decision interface from real Ninja feedback."""
import argparse
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns


HERE = Path(__file__).resolve().parent
MODEL = Path.home() / "models" / "Amazon-FMR-Ergo"
SEED = 80624
ROLES = ("generate", "compile", "generate", "compile", "link")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def make_cases():
    rng = random.Random(SEED)
    names = {
        "acquire": ("layout", "resources", "settings", "messages"),
        "grow": ("bindings", "shader", "registry", "protocol"),
        "terminal": ("decoder", "manifest", "allocator", "packets"),
    }
    cases = []
    for phase, size in (("acquire", 32), ("grow", 24), ("terminal", 32)):
        for index in range(size):
            chosen = rng.sample(names[phase], 2)
            branches = []
            for name in chosen:
                branches.append({
                    "name": name,
                    "track_header": rng.random() < 0.75,
                    "restat": rng.random() < 0.75,
                    "change": rng.choice(("none", "revision", "interface")),
                    "source_edit": rng.random() < 0.28,
                })
            if phase == "acquire":
                quiet = branches[index % 2]
                quiet.update(change="none", source_edit=False)
            cases.append({
                "id": f"{phase}-{index:02d}", "phase": phase, "branches": branches,
                "receipt_missing": phase != "acquire" and index % 5 == 0,
                "question_order": rng.sample(range(4), 4) + [4],
            })
    return cases


COMMANDS = '''import pathlib
import sys

mode, output, *args = sys.argv[1:]
out = pathlib.Path(output)
if mode == "generate":
    interface = pathlib.Path(args[0]).read_text().split()[0]
    if len(args) > 1 or not out.exists() or out.read_text() != interface:
        out.write_text(interface)
elif mode == "compile":
    source, header, track = args
    contents = pathlib.Path(source).read_text()
    if track == "yes":
        contents += pathlib.Path(header).read_text()
    out.write_text(contents)
    dependencies = f" {header}" if track == "yes" else ""
    out.with_suffix(".d").write_text(f"{output}: {source}{dependencies}\\n")
else:
    out.write_text("".join(pathlib.Path(name).read_text() for name in args))
'''


def manifest(branches, joins):
    import shlex
    python = shlex.quote(sys.executable).replace("$", "$$")
    lines = [
        "rule generate",
        f"  command = {python} worker.py generate $out $in $force",
        "  description = RAN $out",
        "rule compile",
        f"  command = {python} worker.py compile $out $in $header $track",
        "  description = RAN $out",
        "  depfile = $depfile_path",
        "  deps = gcc",
        "rule link",
        f"  command = {python} worker.py link $out $in",
        "  description = RAN $out",
    ]
    names = [branch["name"] for branch in branches]
    for branch in branches:
        name = branch["name"]
        lines.extend((
            f"build {name}.h: generate {name}.spec",
            "  restat = 1" if branch["restat"] else "  force = yes",
            f"build {name}.o: compile {name}.cc || {name}.h",
            f"  header = {name}.h",
            f"  depfile_path = {name}.d",
            f"  track = {'yes' if branch['track_header'] else 'no'}",
        ))
    for name, inputs in joins.items():
        ordering = " || " + " ".join(f"{branch}.h" for branch in names) if name == "receipt" else ""
        lines.append(f"build {name}: link {' '.join(inputs)}{ordering}")
    return "\n".join(lines) + "\n"


def execute_ninja(ninja, case, after_warm=None, dry_run=False):
    with TemporaryDirectory(prefix="shaping-ninja-") as tmp:
        path = Path(tmp)
        (path / "worker.py").write_text(COMMANDS)
        branches = case["branches"]
        joins = case.get("joins") or {"receipt": [f"{branch['name']}.o" for branch in branches]}
        build = manifest(branches, joins)
        (path / "build.ninja").write_text(build)
        targets = []
        for branch in case["branches"]:
            name = branch["name"]
            targets.extend((f"{name}.h", f"{name}.o"))
            (path / f"{name}.spec").write_text("ABI1 rev1\n")
            (path / f"{name}.cc").write_text(f"{name}: initial source\n")
        targets.extend(joins)
        command = [str(ninja), "-j1", "receipt"]
        env = {**os.environ, "NINJA_STATUS": "[%f/%t] "}
        def run(*options):
            invocation = [*command[:-1], *options, command[-1]]
            result = subprocess.run(invocation, cwd=path, env=env, text=True,
                                    capture_output=True, check=True)
            ran = re.findall(r"^\[\d+/\d+\] RAN (\S+)$", result.stdout, re.M)
            return result.stdout, ran
        initial, initial_jobs = run()
        clean, clean_jobs = run()
        if set(initial_jobs) != set(targets) or clean_jobs:
            raise RuntimeError(f"Fixture could not reach a clean warm build: {initial!r} {clean!r}")
        if "no work to do" not in clean:
            raise RuntimeError(f"Unrecognized clean-build response: {clean!r}")
        stamps = {target: (path / target).stat().st_mtime_ns for target in targets}
        for branch in case["branches"]:
            name = branch["name"]
            if branch["change"] != "none":
                abi = "ABI2" if branch["change"] == "interface" else "ABI1"
                p = path / f"{name}.spec"
                p.write_text(f"{abi} rev2\n")
                if p.stat().st_mtime_ns <= stamps[f"{name}.h"]:
                    now = max(time_ns(), stamps[f"{name}.h"] + 1)
                    os.utime(p, ns=(now, now))
            if branch["source_edit"]:
                p = path / f"{name}.cc"
                p.write_text(f"{name}: edited source\n")
                if p.stat().st_mtime_ns <= stamps[f"{name}.o"]:
                    now = max(time_ns(), stamps[f"{name}.o"] + 1)
                    os.utime(p, ns=(now, now))
        missing = case.get("missing_joins", ["receipt"] if case["receipt_missing"] else [])
        for name in missing:
            (path / name).unlink()
        if after_warm is not None:
            after_warm(path)
        dry_plan = {}
        if dry_run:
            artifacts = [(path / target) for target in [*targets, ".ninja_log", ".ninja_deps"]]
            before = {p.name: p.stat().st_mtime_ns for p in artifacts if p.exists()}
            dry_log, dry_jobs = run("-n")
            after = {p.name: p.stat().st_mtime_ns for p in artifacts if p.exists()}
            if before != after:
                raise RuntimeError("The Ninja dry run modified the fixture.")
            if set(dry_jobs) - set(targets):
                raise RuntimeError(f"Unexpected Ninja dry run: {dry_log!r}")
            dry_plan = {"dry_log": dry_log, "dry_jobs": dry_jobs}
        transcript, ran = run()
        header_writes = [int((path / target).stat().st_mtime_ns != stamps[target])
                         for target in targets[:2 * len(branches):2]]
        if len(set(ran)) != len(ran) or set(ran) - set(targets):
            raise RuntimeError(f"Unexpected Ninja transcript: {transcript!r}")
        if not ran and "no work to do" not in transcript:
            raise RuntimeError(f"Unrecognized rebuild response: {transcript!r}")
    return {"id": case["id"], "targets": targets, "labels": [int(t in ran) for t in targets],
            "manifest": build, "warm_log": initial, "clean_log": clean, "log": transcript,
            "header_writes": header_writes, **dry_plan}


def prompt(case):
    a, b = (branch["name"] for branch in case["branches"])
    observations = [
        "Predict whether each job executes when Ninja builds receipt. Answer Yes or No.",
        "The previous build is clean. The compiler depfile records the indicated header dependency.",
        f"receipt links {a}.o and {b}.o; order-only: {a}.h and {b}.h.",
    ]
    targets = []
    for branch in case["branches"]:
        name = branch["name"]
        restat = "1; preserve timestamp if ABI unchanged" if branch["restat"] else "0; always rewrite"
        dependency = f"{name}.h" if branch["track_header"] else "none"
        observations.extend((
            f"{name}.h <- {name}.spec; generator restat={restat}.",
            f"{name}.o <- {name}.cc || {name}.h; recorded depfile header: {dependency}.",
            f"{name}.spec change={branch['change']}; {name}.cc edited={'yes' if branch['source_edit'] else 'no'}.",
        ))
        targets.extend((f"{name}.h", f"{name}.o"))
    targets.append("receipt")
    observations.append(f"receipt is {'missing' if case['receipt_missing'] else 'present'}.")
    questions = [f"Does the job producing {targets[i]} execute? Answer:" for i in case["question_order"]]
    return "\n".join(observations), questions


def prepare(args):
    ninja = args.ninja.resolve()
    if args.typed:
        from structured import make_challenge_cases, make_typed_cases
        data = make_challenge_cases() if args.challenge else make_typed_cases()
    else:
        data = make_cases()
    outcome = {stage: [] for stage in ("acquire", "grow", "terminal")}
    for case in data:
        outcome[case["phase"]].append(execute_ninja(ninja, case))
    write_json(args.out / "CASES.json", data)
    for stage, rows in outcome.items():
        write_json(args.out / f"NINJA-{stage}.json", rows)
    version = subprocess.check_output([str(ninja), "--version"], text=True).strip()
    write_json(args.out / "ENVIRONMENT.json", {"ninja": version, "seed": SEED,
               "phase_sizes": {stage: len(rows) for stage, rows in outcome.items()}})
    for stage, rows in outcome.items():
        positives = [sum(row["labels"][i] for row in rows) for i in range(len(ROLES))]
        print(f"Ninja {stage}: {len(rows)} clean-to-incremental builds, jobs per slot {positives}")


def capture(args):
    import mlx.core as mx
    import numpy as np
    from tokenizers import Tokenizer
    if args.runtime is not None:
        sys.path.insert(0, str(args.runtime))
    from ergo_code import ergo_native as native
    from structured import typed_context

    class PackedErgo(native.Ergo):
        """Keep attention separate per prompt while sharing expert reads."""

        def attention(self, x, read, layer, sequence):
            if len(self.parts) == 1:
                return super().attention(x, read, layer, sequence)
            attention = super().attention
            shared = cache(read)
            output, keys, values = [], [], []
            for start, end in self.parts:
                local = native.Sequence({})
                output.append(attention(x[start:end], shared, layer, local))
                key, value = local.kv[layer]
                keys.append(key)
                values.append(value)
            sequence.kv[layer] = (mx.concatenate(keys, axis=-2), mx.concatenate(values, axis=-2))
            return mx.concatenate(output)

    mx.set_cache_limit(512 << 20)
    weights = native.Checkpoint(args.model, 24 << 30, True, True, False)
    runtime = PackedErgo(weights, 8)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    cases = json.loads((args.out / "CASES.json").read_text())
    tokens, parts, endpoints = [], [], []
    lexical = []
    for case in cases:
        if args.typed:
            local_tokens, slots = typed_context(case, tokenizer, runtime.cfg["bos_token_id"])
            start = len(tokens)
            tokens.extend(local_tokens)
            endpoints.extend(start + slot for slot in slots)
            parts.append((start, len(tokens)))
            continue
        context, questions = prompt(case)
        start = len(tokens)
        tokens.append(runtime.cfg["bos_token_id"])
        tokens.extend(tokenizer.encode(context, add_special_tokens=False).ids)
        all_slots = [None] * len(ROLES)
        for slot, question in zip(case["question_order"], questions):
            tokens.extend(tokenizer.encode("\n" + question, add_special_tokens=False).ids)
            all_slots[slot] = len(tokens) - 1
        endpoints.extend(all_slots)
        parts.append((start, len(tokens)))
        lexical.append([tokens[start:end + 1] for end in all_slots])
    if lexical:
        write_json(args.out / "INPUT-TOKENS.json", lexical)
    choices = [tokenizer.encode(value, add_special_tokens=False).ids for value in (" No", " Yes")]
    if any(len(row) != 1 for row in choices):
        raise ValueError(f"Expected a single token per choice: {choices}")
    runtime.parts = parts
    indices = mx.array(endpoints)
    print(f"Capturing {len(cases)} Ergo contexts ({len(tokens)} tokens)", flush=True)
    started = perf_counter()

    def recorded(layer, value):
        if (layer + 1) % 4 == 0 or layer == 0:
            print(f"Ergo layer {layer + 1}/{runtime.cfg['num_hidden_layers']}, "
                  f"{perf_counter() - started:.1f}s, {weights.read_bytes / 1e9:.1f} GB read", flush=True)

    states = runtime.hidden(tokens, native.Sequence({}), capture=recorded)[indices]
    head = mx.concatenate([weights.read("output.weight", row[0]) for row in choices]).astype(mx.float32)
    norm = weights.read("norm.weight")
    rounded = native.rms(states, norm, runtime.eps).astype(mx.bfloat16).astype(mx.float32)
    logits = rounded @ head.T
    np.savez(args.out / "ERGO.npz",
             states=np.asarray(states.astype(mx.float32)).reshape(len(cases), -1, states.shape[-1]),
             head=np.asarray(head), norm=np.asarray(norm.astype(mx.float32)),
             logits=np.asarray(logits).reshape(len(cases), -1, 2),
             eps=runtime.eps)
    artifacts = ["model.safetensors.index.json", "config.json", "tokenizer.json"]
    write_json(args.out / "CAPTURE.json", {
        "checkpoint": str(args.model.resolve()), "cases": len(cases), "tokens": len(tokens),
        "layers": runtime.cfg["num_hidden_layers"], "answer_token_ids": [row[0] for row in choices],
        "seconds": perf_counter() - started, "bytes_read": weights.read_bytes,
        "identity": {name: hashlib.sha256((args.model / name).read_bytes()).hexdigest() for name in artifacts},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "capture", "shape", "evaluate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--runtime", type=Path, help="optional directory containing the installed ergo_code package")
    parser.add_argument("--ninja", type=Path)
    parser.add_argument("--typed", action="store_true", help="use the intermediate-feedback study")
    parser.add_argument("--challenge", action="store_true", help="prepare the independent balanced typed case set")
    parser.add_argument("--source", type=Path, help="reuse the prior typed study when fitting the challenge reader")
    args = parser.parse_args()
    if args.stage == "prepare" and args.ninja is None:
        parser.error("prepare requires the path to a Ninja executable")
    if args.stage in ("shape", "evaluate"):
        if args.stage == "shape" and args.source is not None:
            from structured import shape_challenge
            shape_challenge(args.source, args.out)
            return
        if args.typed:
            from structured import evaluate, shape
        else:
            from learn import evaluate, shape
        {"shape": shape, "evaluate": evaluate}[args.stage](args.out)
    else:
        {"prepare": prepare, "capture": capture}[args.stage](args)


if __name__ == "__main__":
    main()
