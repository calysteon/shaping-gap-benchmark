# Prime Folds · checkpoint results

The frozen input circuit uses the same twelve source fragments across two paths. This checkpoint searches how to schedule those paths, keeps the starting phase explicit, and uses the circuit’s existing bridges on switches. The supplied circuit has 15,528 bytes of numerical arrays. The circuit digest is recorded in [CIRCUIT.json](data/CIRCUIT.json).

## Search, seal, and replay

| Stage | Measured work or outcome |
|---|---:|
| Primitive cycles enumerated, periods 1–18 | 31,042 |
| Mixed-cycle starting phases screened | 62,080 |
| Screen sequence replays | 1,489,920 |
| Shortlisted phases evaluated on protection | 1,298 |
| Protection sequence replays | 560,736 |
| Cycles sealed with a passing phase | 106 |
| Sealed cycles passing the terminal panel | 3 |
| Terminal sequence replays per assessment | 244,224 |
| Promotion sequence replays, including two one-path controls | 368,640 |

The three terminal successes were `LLR`, `LLLLLR` and `LLLLLRLLR`, each at phase zero. An independent search run regenerated all 106 sealed schedules and their phases. All 106 terminal outcomes reproduce in a separate operation. Exhaustive word enumeration independently agrees with the primitive-cycle generator through period 10. The Euler-product coefficients computed from the generated counts agree through period 18. A cycle’s terminal pass means exact agreement on the declared samples, across the three tasks and three route conditions.

## Streaming deployment and promotion

The first load check used the shortest terminal-passing mixed fold, `LLR`. It returned 100,000 replies, of which 99,892 were exact. All 108 mismatches were in running XOR with the left path unavailable. Every reply was checked by independent integer code. [Initial load evidence](data/LOAD.json)

The promotion policy used a distinct panel of 8,192 cases for every candidate, task and route condition. Each of the three mixed finalists missed some left-out XOR cases. Promotion retained `LLR` for eight conditions and chose the one-path cycle `R` for the remaining condition. The declared fault mode is available before dispatch. [Promotion evidence](data/PROMOTION.json)

The promoted policy returned **100,000 of 100,000 exact replies on a fresh stream**, balanced across the nine conditions. The local command ran in a separate working directory using the small circuit and the archived protocol. The load check reported 6.36 seconds including startup and re-verification on the recorded Mac. The result is finite sample evidence. [Promoted load evidence](data/LOAD-PROMOTED.json)

The initial load audit can be reproduced by passing `--fold a8398c93dc48d7de4c0f72d270e02d46f48f3e901bc24faf08fd3d197a9fa744 --seed 11440461` to `load_check.py`. The promoted load audit used seed `11560677` with the default promotion map.
