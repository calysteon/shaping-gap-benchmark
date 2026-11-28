# Source component provenance

The fragment bank derives from the published Qwen3-0.6B-MLX-4bit checkpoint at
revision `173234aa840d113125e9f2271100ddbaf16c9620`, using the extracted and
materialized components released in Shaping Gap Benchmark Checkpoints 05/08.
It is a transformed component bank, not a complete language model.

The operator task additionally uses six selected banks from that checkpoint and
Qwen3-1.7B-MLX-4bit revision `21457c6f51ed54a7c16e988c0844db973815c137`.
Their array hashes, coordinates and numerical fidelity checks are in
`operators/manifest.json`. They are the same arrays published with Checkpoint 09.

Upstream model terms and attribution are retained in `QWEN-LICENSE`.

- https://huggingface.co/Qwen/Qwen3-0.6B-MLX-4bit
- https://huggingface.co/Qwen/Qwen3-1.7B-MLX-4bit
- https://github.com/calysteon/shaping-gap-benchmark

The game adapter installs ViZDoom separately and does not redistribute a game
engine or scenario WAD. ViZDoom retains its upstream terms. NumPy, SciPy (used
by earlier independent analysis) and optional matplotlib retain their respective
licenses; those libraries are not vendored here.

Task-learning kernels and numerical construction code are identified in the
checkpoint's provenance receipt. PPO and numerical linear algebra are established
building blocks; the harness does not assert their invention.
