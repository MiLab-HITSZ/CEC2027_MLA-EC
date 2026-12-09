# CEC2027 validation and reporting

Validation/reporting tools are deliberately separate from attack execution.
They do not launch algorithm batches or allocate GPU workers.

| Module | Responsibility |
|---|---|
| `validate_models.py` | Validate all configured model/checkpoint pairs, normalization and output contracts |
| `validate_pipeline.py` | Validate generated pools and Track 1/2 public Problem query interfaces end to end |
| `summarize_results.py` | Aggregate completed sequential-run summaries into CSV and Markdown reports |

Run from the repository root:

```bash
export MLAE_RESOURCE_ROOT=/home/dyy/code/MLAE_competition_cec2027_resources
export PYTHONPATH="$PWD/src:$PYTHONPATH"
PY=/home/dyy/miniconda3/envs/py_mlae/bin/python

$PY -m mlae.benchmarks.cec2027.validation.validate_models --help
$PY -m mlae.benchmarks.cec2027.validation.validate_pipeline --help
$PY -m mlae.benchmarks.cec2027.validation.summarize_results --help
```

Both validators use the supplied fixed pools and checkpoints. Reports are written under `$MLAE_RESOURCE_ROOT/competition/2027/test/` by default.
