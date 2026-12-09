# CEC2027 入门：用差分进化（DE）运行两个 Track

[minimal_de.py](minimal_de.py) 参考 [CEC2026 的 Python 示例](https://github.com/MiLab-HITSZ/CEC2026_MLA-EC/blob/main/main.py)，把问题设置和算法参数分别集中在 `proConfig` 和 `DE_CONFIG`。默认用 DE/rand/1/bin 在两个 Track 各跑一遍 `mlliw / voc2012` 的第 0 个样本。两条赛道共享同一张干净图像和同一组目标标签。[run_de.py](run_de.py) 通过命令行接受参数，适合换样本或批量试跑。

| 赛道 | Oracle 返回 | DE 用来比较候选的损失 |
| --- | --- | --- |
| Track 1（`score_based`） | 每类概率 `feedback.scores` | 目标方向的 margin 损失之和 |
| Track 2（`decision_based`） | 每类二值预测 `feedback.labels` | 与目标标签不一致的类别数 |

两个 Track 都要求隐藏一个原始正标签、添加一个原始负标签，并保持其他标签不变。当前配置的输入为 448 × 448 RGB，像素范围 [0, 1]，判定阈值为 0.5，扰动约束为 L2 ≤ 77.596，正式配置的优化查询上限为每样本 10,000。示例用较小预算演示调用，尤其是 Track 2 的标签错配数容易出现平局，简单 DE 的结果适合作为入门参考。

## 1. 在 ssh_8 上运行

先登录 `ssh ssh_8`，然后在远程 Bash 中执行：

```bash
cd /home/dyy/code/MLAE_competition_cec2027
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY=/home/dyy/miniconda3/envs/py_mlae/bin/python

"$PY" -m mlae.benchmarks.cec2027.example.minimal_de
```

修改 `minimal_de.py` 顶部这两组配置即可改跑其他组合：

| 配置 | 内容 |
| --- | --- |
| `proConfig` | `data_dir` 为资源根目录，`model` 和 `dataset` 决定 checkpoint 与样本池，`tracks`、`sample_index`、`max_eval`、`device` 控制本次运行。 |
| `DE_CONFIG` | `population_size` 为种群大小，`mutation` 对应 F，`crossover` 对应 CR，`algorithm_seed` 控制 DE 的随机数。 |

最小示例只跑单张样本，直接使用这两个配置里给出的 `algorithm_seed` 和 `problem_seed`。输出包含每条赛道的成功状态、扰动是否可行，以及优化和最终判定的查询数。

命令行版本支持指定 GPU、数据集、模型和样本范围。完整参数可用 `--help` 查看：

```bash
"$PY" -m mlae.benchmarks.cec2027.example.run_de \
  --track 2 --model mlliw --dataset coco2017 --device cuda:0 \
  --start-index 10 --samples 3 --max-eval 64 \
  --population-size 8 --mutation 0.5 --crossover 0.9 \
  --algorithm-seed 2027 --problem-seed 1234
```

- `--track` 可取 `1`、`2`、`both`。选择 `both` 时按 Track 1、Track 2 的顺序运行。
- 模型 ID 为 `mlliw`、`mlgcn`、`mldecoder`、`q2l`。数据集 ID 为 `voc2012`、`coco2017`、`mlrsnet`，类别数分别为 20、80、60。
- `--start-index` 从 0 开始。`--samples` 是从该位置开始连续取的数量，上例使用索引 10、11、12。每个模型和数据集组合有 200 张固定样本。
- `--max-eval` 按候选图像计数，一次批量查询 8 张就消耗 8 次。示例要求 `4 <= population-size < max-eval <= 10000`，为差分变异留出预算。种群越大，单次推理批的显存开销越高。
- `--device` 用 `cpu` 或 `cuda:N`。如果已设置 `CUDA_VISIBLE_DEVICES`，`N` 是进程内的可见编号，例如 `CUDA_VISIBLE_DEVICES=4` 时用 `--device cuda:0` 访问物理 GPU 4。

示例逐样本打印 JSON 指标。底层数据集和模型初始化也可能打印日志。若要单独保存示例 JSON，可以在 Bash 中使用：

```bash
set -o pipefail
"$PY" -m mlae.benchmarks.cec2027.example.run_de --track both --device cpu \
  | awk '/^\{/' > cec2027_de_example.jsonl
```

`feasible` 表示返回的扰动满足像素和范数约束，`success` 表示平台最终判定是否达到目标。优化器用的次数在 `optimizer_queries`，平台对可行结果的最终复查通常另计 1 次 `judging_queries`，`total_queries` 是两者之和。小预算跑通时可能得到 `feasible=true, success=false`。两种距离都基于 [0, 1] 像素空间。

## 2. 设置 checkpoint 和固定样本池路径

资源文件夹可以放在任意位置。只需在 [`minimal_de.py`](minimal_de.py) 顶部把完整路径填入 `proConfig["data_dir"]`。在 `ssh_8` 上已预设为：

```python
proConfig["data_dir"] = "/home/dyy/code/MLAE_competition_cec2027_resources"
```

在自己写的 Python 代码中，把路径传给 `CEC2027ProblemSet(..., data_dir=proConfig["data_dir"])`。其他命令行工具默认读取与代码目录并列的同名 `_resources` 文件夹。

| 用途 | 相对于 `proConfig["data_dir"]` 的位置 |
| --- | --- |
| 模型 checkpoint | `checkpoints/best/<dataset>/<model>/model_best.pth` 或 `model_best.pth.tar` |
| 固定样本图像 | `competition/2027/images/<dataset>/<model>/` |
| 固定样本标签、索引和 manifest | `competition/2027/targets/<dataset>/<model>/` |
| COCO 2017 和 MLRSNet 的 ML-GCN 图资源 | `datasets/processed/` 下各数据集对应的 `ml_gcn/` 目录 |

两个 Track 直接读取已经生成的样本。运行比赛和检查模型、样本池时只需保留上表中的资源。VOC 2012 的 ML-GCN 图资源随代码提供。

- Checkpoint 两个文件名同时存在时，加载器优先选 `model_best.pth`。随包提供的 manifest 使用资源根目录下的相对路径，并核对文件大小和修改时间。复制资源目录时可用 `rsync -a` 保留时间戳。
- 若只需把固定样本移到另一处，可以在 Python 中传 `CEC2027ProblemSet(..., competition_root="/absolute/path/to/2027")`。该目录应同时包含 `images/` 和 `targets/`。

## 3. 随机数和复现

| 设置 | 作用 |
| --- | --- |
| `--algorithm-seed` | DE 的随机数。控制种群初始化、变异选取、交叉。 |
| `--problem-seed` | Runner 创建问题实例时使用的独立随机源。固定池的图像和目标已经存盘。 |
| Track 配置中的 `sample_seed` | 生成固定池时的样本选择种子，当前为 2027。生成器按模型与数据集派生子种子。 |
| Track 配置中的 `target_spec.seed` | 生成固定目标标签时的种子，当前为 1234。 |

示例把命令行的两个种子分别加上样本索引。例如 `--algorithm-seed 2027 --problem-seed 1234 --start-index 10` 会给首个样本使用 2037 和 1244。`both` 下同一索引在两个 Track 使用同一对种子。Runner 为每次调用分别创建 `numpy.random.Generator`，自定义算法应使用传给构造函数的 `rng`。复现实验时同时记录 checkpoint、样本池、样本索引、种子、预算、算法参数和运行环境。

## 4. 用平台写自己的算法

[minimal_de.py](minimal_de.py) 展示了 `CEC2027ProblemSet → AttackRun → AttackRunner` 的最短调用链。核心调用如下，其中 `registry` 是算法注册表，`algorithm_id` 是所选算法的注册 ID：

```python
pool = CEC2027ProblemSet("1", "mlliw", "voc2012", device="cuda:0")
run = AttackRun(
    sample=pool.create_sample(0),
    config=pool.attack_config(max_queries=32),
    algorithm_id=algorithm_id,
    backend=pool.backend(),
    algorithm_seed=2027,
    problem_seed=1234,
    options={"population_size": 8, "mutation": 0.5, "crossover": 0.9},
)
result = AttackRunner(registry).run(run)
```

1. 实现一个类，定义 `algorithm_id`、`access`、`supported_tasks`、`__init__(self, options, rng)` 和 `run(self, problem)`。两个 CEC2027 Track 的任务类型都是 `AttackTask.CLASSIFICATION`。
2. 从 `problem.sample.image` 取得 CHW 的浮点原图。用 [projection.py](../../../algorithms/projection.py) 的 `project(delta, problem.sample.image, problem.config)` 将候选扰动投影到范数和像素范围内。
3. 将扰动加到原图后，用 `problem.oracle.query(images)` 提交单张 CHW 或批量 NCHW 完整图像。批大小应小于或等于 `problem.remaining_queries`；模型调用与记账由 Oracle 接管。
4. 用 `problem.objective.components(feedback).sum(axis=1)` 比较候选，用 `problem.objective.succeeded(feedback)` 判断哪些候选达到目标。示例只更改 DE 的访问类型，沿用 [differential_evolution.py](../../../algorithms/differential_evolution.py) 中的变异、交叉和选择。Track 2 的目标函数根据二值标签工作。
5. 返回形状为 `(problem.sample.dimension,)` 的有限 `float32` 扰动。Runner 检查约束、复查最终结果、统计查询数并返回 `AttackResult`。

本副本的算法注册表已经登记同一套 DE 的两个赛道版本。自定义算法如需接入顺序评估或 GPU 调度，在 [算法注册表](../../../../../configs/algorithms/registry.yaml)的 `entries` 增加对应的 `id`、`class_path`、`access`、`tasks`、`options` 和 `version`。

```bash
"$PY" -m mlae.benchmarks.cec2027.execution.sequential \
  --track both --algorithms differential_evolution cec2027_example_decision_de \
  --models mlliw --datasets voc2012 --samples 3 --max-eval 100 \
  --run-index 1 --device cuda:0 \
  --output ./results/de_example
```

批量入口使用算法类的默认参数，原生 DE 的默认种群为 20。自定义 DE 参数可直接用本示例的命令行，或在 Python 中传 `AttackRun.options`。批量入口使用 `algorithm_seed = 2027 + sample_index + 1000003 * (run_index - 1)` 和 `problem_seed = 1234 + sample_index`。各作业会写 JSONL、运行 manifest 和汇总 JSON，并可跳过已完成的记录。更换模型权重、算法参数或查询上限时请使用新的输出目录。

## 5. 排查常见问题

- `No module named mlae`：从仓库根目录设置 `PYTHONPATH`，并检查所用 Python 环境。
- `No selected checkpoint`：检查模型和数据集 ID、资源根及 checkpoint 文件名。`checkpoint ... differs from the pool manifest` 时检查 `targets/<dataset>/<model>/manifest.json` 中的 `checkpoint`。
- `CEC2027 targets are missing`：检查固定样本池根目录，确认已部署与 checkpoint 匹配的样本和标签。`--samples 1` 只限制本次运行的样本数，问题集仍会检查完整的 200 张固定池。
- `algorithm access/task is incompatible`：检查算法 ID 和 `access`。Track 1 对应 `score_based`，Track 2 对应 `decision_based`。
- CUDA 显存不足：选择有空余显存的 GPU，降低本示例的 `--population-size`，或切到 CPU。
