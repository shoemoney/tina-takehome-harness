# Changelog

## 1.1.0 (2026-12-11)

- `TAKEHOME` env var sets where the take-home is; a missing take-home now fails with a one-line error.
- `--tune` is accepted at any position after the program path.
- Submission header states provenance; new `--author` option records who wrote the program.
- Crossover no longer crashes on a plateau (IndexError when the ten best share one cycle count).
- Moved or renamed run folders resume and submit (ledger paths resolved under the current checkout).
- `ctl.sh` works in a fresh clone and prints usage.
- `status.py` runs from any folder, with usage and clear errors.
- `.gitignore` covers `*.knobs.json` and `local/`.
- `==` and `!=` on an IR value raise a helpful error instead of silently returning a Python bool.
- Docs: baseline is 8,813; the model-alone program scores 1,198 on the released code (1,201 as recorded during the run); evaluation is resource-limited and not a sandbox.

## 1.0.0 (2026-12-10)

- First public release of the harness: IR and scheduler (`kir.py`), optimizer passes (`kopt.py`), evaluator and
  knob tuner (`evalprog.py`), evolution loop and prompts (`evolve.py`, `prompts.py`).
- Results on Anthropic's performance take-home: 1,201 cycles by the local model alone, 980 with the optimizer.
- Kernel programs and run logs are not included, at the take-home's request.
