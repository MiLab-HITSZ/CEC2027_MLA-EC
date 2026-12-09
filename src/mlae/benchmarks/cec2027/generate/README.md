# CEC2027 pool generation

- `generate_samples.py` is the orchestration entry point. It reads the shared
  Track configuration, builds registered model/checkpoint pairs, selects the
  validation samples and controls overwrite/backup behavior.
- `pool.py` implements the deterministic reservoir-sampling export and writes
  the existing image files, target arrays, sample manifest and source indices.

The pool export function was moved from `mlae.problems.data.generate` without
changing its implementation. Generic/legacy dataset generation remains in
`mlae.problems.data.generate`; CEC2027-specific pool creation now belongs
only to this package.

Run from the repository root:

```bash
export MLAE_RESOURCE_ROOT=/home/dyy/code/MLAE_competition_cec2027_resources
export PYTHONPATH="$PWD/src:$PYTHONPATH"
PY=/home/dyy/miniconda3/envs/py_mlae/bin/python
$PY -m mlae.benchmarks.cec2027.generate.generate_samples --help
```

Do not change target rules, sample seeds, image transforms, pool manifests or
existing pool contents as part of source organization.
