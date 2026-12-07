"""Task 4 - Prefect workflow: preprocessing -> feature store -> training -> evaluation -> registry -> freeze.
Run:  python flow.py"""
import uuid
from prefect import flow, task, get_run_logger
from slapipe import pipeline as P


@task(name="generate-and-split-data")
def t_data():
    data, manifest = P.prepare_data()
    get_run_logger().info(f"datasets created: {manifest}")
    return data


@task(name="compare-feature-sets")
def t_features(data, wid):
    lg = get_run_logger()
    best_fs, table = P.compare_feature_sets(data, wid, log=lg.info)
    lg.info(f"selected feature set (validation): {best_fs}")
    return best_fs


@task(name="train-tune-compare-models")
def t_train(data, fs, wid):
    lg = get_run_logger()
    results = P.train_candidates(data, fs, wid, log=lg.info)
    table = P.comparison_table(results)
    best = P.select_best(results)
    lg.info(f"best model on validation macro-F1: {best}")
    return results, best


@task(name="evaluate-register-freeze")
def t_final(results, best, data, wid):
    lg = get_run_logger()
    res, meta = P.finalize(results, best, data, wid, log=lg.info)
    lg.info("\n" + res.round(4).to_string(index=False))
    return res


@flow(name="sla-breach-mlops", log_prints=True)
def sla_flow():
    wid = uuid.uuid4().hex[:8]
    data = t_data()
    fs = t_features(data, wid)
    results, best = t_train(data, fs, wid)
    return t_final(results, best, data, wid)


if __name__ == "__main__":
    sla_flow()
