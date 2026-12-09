# CEC2027 Benchmark for Black-Box Multi-Label Adversarial Examples

This repository provides two benchmark tracks for evolutionary optimization on targeted multi-label adversarial examples. Both tracks use the same fixed images, target labels, and model checkpoints. The included DE/rand/1/bin example runs on either track.

| Track | Model feedback | DE compares candidates using |
| --- | --- | --- |
| 1 · Score-based | One probability per class | A loss based on the probability margin for each target label |
| 2 · Label-only | One binary prediction per class | The number of predicted labels that differ from the target |

## Dataset and checkpoint preparation

The benchmark covers four models and three datasets. Each model–dataset pair has a fixed pool of 200 clean images, for 2,400 samples across 12 pairs. Each saved image has one positive label to hide and one negative label to add. All other labels must be preserved.

| Dataset | Dataset ID | Classes |
| --- | --- | ---: |
| PASCAL VOC 2012 | `voc2012` | 20 |
| MS COCO 2017 | `coco2017` | 80 |
| MLRSNet | `mlrsnet` | 60 |

Model IDs are `mlliw`, `mlgcn`, `mldecoder`, and `q2l`. On `ssh_8`, the code and resources are already in separate directories. 

### Resource layout

```text
MLAE_COMPetition_cec2027_resources/
├── checkpoints/best/<dataset>/<model>/
│   └── model_best.pth  or  model_best.pth.tar
├── datasets/
│   └── processed/
│       ├── coco2017/ml_gcn/           # graph and word vectors
│       └── mlrsnet/ml_gcn/           # graph and word vectors
└── competition/2027/
    ├── images/<dataset>/<model>/      # fixed 448 × 448 RGB images
    └── targets/<dataset>/<model>/    # labels, masks, indices, and manifest.json
```

资源文件路径：[Google Drive](https://drive.google.com/file/d/1EOUpiZdruGX3vINbq8oj5UDSG7HpslSH/view?usp=drive_link)

### Set the resource directory

Place the resource folder anywhere on your machine and set its full path in `proConfig["data_dir"]` at the top of [`minimal_de.py`](src/mlae/benchmarks/cec2027/example/minimal_de.py).

```python
proConfig["data_dir"] = "/home/dyy/code/MLAE_competition_cec2027_resources"
```

The example loads the fixed images and targets, matching checkpoints, and ML-GCN graph files from that directory. The bundled manifests refer to checkpoints by paths relative to the resource folder. Preserve checkpoint modification times when copying the folder, for example with `rsync -a`.

On `ssh_8`, the path in the Python example is already set. The other command-line tools find the resource folder automatically when it sits next to the code directory with the same name and an `_resources` suffix.

## Usage example

Run [minimal_de.py](src/mlae/benchmarks/cec2027/example/minimal_de.py) from the repository root. It runs DE on sample 0 of the ML-LIW / VOC 2012 pool in both tracks. The `proConfig` and `DE_CONFIG` dictionaries define the problem and optimizer settings.



To adjust parameters from the command line, use the same resource folder alongside the code directory and run:

```bash
"$PY" -m mlae.benchmarks.cec2027.example.run_de \
  --track both --model mlliw --dataset voc2012 --device cpu \
  --start-index 0 --samples 1 --max-eval 32 \
  --population-size 8 --mutation 0.5 --crossover 0.9 \
  --algorithm-seed 2027 --problem-seed 1234
```

## Configuration details

The repository's track settings are in [score_based.json](configs/benchmarks/cec2027/score_based.json) and [label_only.json](configs/benchmarks/cec2027/label_only.json).

| Setting | Current configuration or usage |
| --- | --- |
| Track | `1` for scores, `2` for binary predictions |
| Input | 448 × 448 RGB, pixel values in `[0, 1]` |
| Label threshold | 0.5 |
| Perturbation constraint | L2 distance ≤ 77.596 in pixel space |
| Optimizer budget | 10,000 queries per sample in the track configuration. The example uses 32 by default. Each image in a batch counts as one query. |
| DE parameters | `population_size`, `mutation` (F), and `crossover` (CR). The example defaults are 8, 0.5, and 0.9. |
| Run seeds | The example adds the sample index to the supplied algorithm and problem seeds. Defaults are 2027 and 1234. The two random number generators are independent. |
| Pool seeds | `sample_seed=2027` controls sample selection and `target_spec.seed=1234` controls target generation. Both apply when building the fixed pool. |

A successful result satisfies the perturbation constraint and matches the full target label vector. The runner records optimization queries and final judging queries separately. For feasible results, one final model evaluation checks the submitted perturbation and contributes to `total_queries`.

## Run a batch or add an algorithm

Use the sequential runner to write per-sample JSONL and a summary JSON. Each track uses its registered DE variant. Repeating the same job can resume from completed samples.

```bash
"$PY" -m mlae.benchmarks.cec2027.execution.sequential \
  --track both --algorithms differential_evolution cec2027_example_decision_de \
  --models mlliw --datasets voc2012 --samples 3 --max-eval 100 \
  --run-index 1 --device cuda:0 --output ./results/de_example
```

The sequential runner uses the algorithms' default parameters. It derives the algorithm seed as `2027 + sample_index + 1000003 * (run_index - 1)` and the problem seed as `1234 + sample_index`. For one host with several GPUs, see [the GPU scheduler](src/mlae/benchmarks/cec2027/execution/gpu_scheduler.py).

To add an algorithm, implement `run(problem)` using the track's `problem.oracle` and register the class ID, access mode, and option schema in [the algorithm registry](configs/algorithms/registry.yaml). The runner expects a flattened perturbation vector. See the [DE example](src/mlae/benchmarks/cec2027/example/run_de.py) and the [detailed Chinese guide](src/mlae/benchmarks/cec2027/example/README.md) for the full interface, paths, and reproducibility settings.
