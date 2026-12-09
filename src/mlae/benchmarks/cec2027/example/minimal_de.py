"""Run DE/rand/1/bin on one fixed sample in each CEC2027 track."""
from mlae.attack import AttackRun, AttackRunner
from mlae.benchmarks.cec2027.pool import CEC2027ProblemSet


proConfig = {
    "tracks": ("1", "2"),  # Use ("1",) for scores or ("2",) for labels.
    "model": "mlliw",
    "dataset": "voc2012",
    "data_dir": "/home/dyy/code/MLAE_competition_cec2027_resources",
    "sample_index": 0,
    "max_eval": 32,  # Optimizer queries per sample.
    "problem_seed": 1234,
    "device": "cpu",
}

DE_CONFIG = {
    "algorithm_seed": 2027,
    "options": {
        "population_size": 8,
        "mutation": 0.5,  # F
        "crossover": 0.9,  # CR
    },
}

ALGORITHM_BY_TRACK = {
    "1": "differential_evolution",
    "2": "cec2027_example_decision_de",
}


def main():
    runner = AttackRunner()
    for track in proConfig["tracks"]:
        pool = CEC2027ProblemSet(
            track, proConfig["model"], proConfig["dataset"],
            device=proConfig["device"],
            data_dir=proConfig["data_dir"],
        )
        result = runner.run(AttackRun(
            sample=pool.create_sample(proConfig["sample_index"]),
            config=pool.attack_config(max_queries=proConfig["max_eval"]),
            algorithm_id=ALGORITHM_BY_TRACK[track],
            backend=pool.backend(),
            algorithm_seed=DE_CONFIG["algorithm_seed"],
            problem_seed=proConfig["problem_seed"],
            options=DE_CONFIG["options"],
        ))
        print(
            f"Track {track} | sample={result.sample_id} | success={result.success} | "
            f"feasible={result.feasible} | optimizer_queries={result.optimizer_queries} | "
            f"judging_queries={result.judging_queries}"
        )
        del pool


if __name__ == "__main__":
    main()
