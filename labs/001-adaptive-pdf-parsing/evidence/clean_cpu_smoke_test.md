# Clean CPU smoke test

- Date: 2026-07-20
- Platform: Windows 11
- Python: 3.12
- GPU required: no
- Command: `powershell -ExecutionPolicy Bypass -File .\ci_smoke.ps1`
- Result: `13 passed in 6.42s`
- End-to-end wall time including first dependency installation: 126 seconds

The test created a fresh `.venv-ci`, installed only `requirements-ci.txt`, installed
the package in editable mode without dependency or build isolation, generated the
controlled PDF, and ran all deterministic tests. The virtual environment and
generated PDF are excluded from Git.

This smoke test validates packaging, deterministic routing features, controlled
data generation, and unit-level behavior. It does not rerun the GPU-dependent
Docling layout, TableFormer, or SmolVLM stages.
