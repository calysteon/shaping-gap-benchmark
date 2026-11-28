Third-party provenance
======================

The experiment uses the public Qwen/Qwen3-0.6B-MLX-4bit checkpoint, pinned to
revision 173234aa840d113125e9f2271100ddbaf16c9620. It derives from Qwen3-0.6B.
The full checkpoint is excluded. The supplied measured down columns, calibrated
representations and native observations are derived from that frozen checkpoint.

Qwen model terms and attribution are retained in ``third-party/QWEN-LICENSE``.
The derived arrays have been extracted or transformed for this benchmark; they
are not an unchanged full Qwen checkpoint. Model sources:

* https://huggingface.co/Qwen/Qwen3-0.6B-MLX-4bit
* https://huggingface.co/Qwen/Qwen3-0.6B

Native execution imports MLX and MLX-LM as dependencies. This artifact does not
vendor those libraries. Their project sources are:

* https://github.com/ml-explore/mlx
* https://github.com/ml-explore/mlx-lm

The manuscript bibliography identifies the research building blocks used by the
method. Its reference implementation was written for this research project.

Checkpoint 03 model substrate
-----------------------------

Qwen/Qwen3-1.7B-MLX-4bit, revision
21457c6f51ed54a7c16e988c0844db973815c137, is additionally used in Checkpoint 03.
The upstream model card identifies Apache-2.0. The existing Qwen license copy
is retained at third-party/QWEN-LICENSE. Model weights are downloaded separately.
Checkpoint 03 also uses Qwen/Qwen3-0.6B-MLX-4bit at its recorded pinned revision.

Checkpoint 05 extracted component banks
---------------------------------------

Checkpoint 05 includes selected materialized gate/up rows, normalization-folded
rows and down columns derived from both pinned Qwen3 checkpoints above, with
model revisions and numerical fidelity in data/banks/manifest.json. These small
derived banks are redistributed with the retained upstream Qwen license and
attribution. They are transformed arrays, not unchanged full source models.
The separate Gaussian controls are generated with matched row norms.

Checkpoint 06 recruitment pools and application data
----------------------------------------------------

Checkpoint 06 redistributes selected frozen pretrained parameter rows under the
same Qwen3 model provenance and terms listed above and in Checkpoint 05. Its
pool manifests record exact source parameter digests, unit coordinates and
original-module numerical fidelity. These arrays are selected component banks,
not complete source language models.

The UCI Appliances Energy Prediction dataset is by Luis Candanedo (2017),
DOI https://doi.org/10.24432/C5VC8G, licensed under Creative Commons Attribution
4.0 International: https://creativecommons.org/licenses/by/4.0/.
Unmodified source CSV and ZIP, download receipt and attribution are in
``checkpoints/06-cumulative-contract-interfaces/data/application/``.
The forecast study uses univariate appliance consumption from one house.
Derived forecasts and numerical features are identified separately.

Checkpoint 07 native fragments and Doom environment
-----------------------------------------------------

Checkpoint 07 reuses the Qwen3-0.6B-derived materialized gate/up fragment bank
from Checkpoint 05, context151003, under the same pinned source revision,
upstream Qwen license and attribution. Its nine-dimensional compiled arrays
are transformed native responses, not a complete language model. Native down
projections and the source transformer graph are not used by the game controller.

ViZDoom1.3.2 supplies the game environment and Basic scenario. It is installed
as an external dependency; game executables, WAD files and dependency source
are not vendored. Gameplay images/video are recorded from that environment.
ViZDoom and its game resources retain their upstream licensing:
https://github.com/Farama-Foundation/ViZDoom .

Generic quadratic-interface code is reused from Checkpoint 06. All new canonical
training/reconstruction entry points and the complete captured runner records
are included in checkpoints/07-autonomous-capability-construction.

Checkpoint 08 first-acquisition runtime
---------------------------------------

Checkpoint08 reuses the same Qwen3-0.6B-derived compiled gate/up component bank
as Checkpoint07, with unchanged source coefficients and inherited upstream
attribution/license. Random visual/action arrays are newly generated; learned
interfaces and acquired bindings are experiment outputs. ViZDoom remains an
external dependency; no game executable or scenario WAD is bundled. PPO is an
independently implemented standard optimizer, credited to Schulman et al. (2017).
Source code, coefficients, complete captured runner records and provenance are
included in checkpoints/08-contract-driven-capability-construction.

Checkpoint 09 source-derived quantum programs
----------------------------------------------

Checkpoint 09 includes six full-width transformed component banks derived from
the same pinned Qwen3 0.6B/1.7B checkpoints. Source coordinates, revisions,
parameter and file digests, and original numerical fidelity checks are in
checkpoints/09-reusable-construction/assets/manifest.json. Upstream model
terms and attribution remain in third-party/QWEN-LICENSE. These are selected
materialized rows/columns, not complete source models. Quantum reference games
and program-library research are attributed in the checkpoint paper.

Checkpoint 10 task adaptation harness
--------------------------------------

The harness includes the same transformed Qwen3 component arrays and pinned
revisions documented in Checkpoints05/08/09. Its assets retain the upstream
Qwen license and attribution. The optional ViZDoom engine/scenario is installed
separately. Kernel provenance, source file hashes and established numerical/PPO
building blocks are documented in the checkpoint guide and package notices.
