# Changelog

## 1.0.0 (2026-12-10)

- First public release of the harness: IR and scheduler (`kir.py`), optimizer passes (`kopt.py`), evaluator and
  knob tuner (`evalprog.py`), evolution loop and prompts (`evolve.py`, `prompts.py`).
- Results on Anthropic's performance take-home: 1,201 cycles by the local model alone, 980 with the optimizer.
- Kernel programs and run logs are not included, at the take-home's request.
