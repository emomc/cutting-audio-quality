"""Compare temporal features and threshold transfer on the fixed same-cut development cohort."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_curve

from 泛化升级 import fit_high_band_logistic, score, select_threshold, write_csv
from 同刀一致性训练 import BY_INSTALLATION, METRICS, V3, fit_installations, proxy_data, summarize, training_mask


METHODS = ("分位置频谱", "两路加时序", "次要声道加时序",
           "分位置频谱：分位差迁移", "难正常样本加权1.5", "难正常样本加权3", "难正常样本加权5")


def hard_normals(data, selected, position, multiplier):
    x, y, batch = data.x[selected], data.y[selected], data.batches[selected]
    if position == 0:
        x = x.reshape(-1, x.shape[-1])
        y, batch = np.repeat(y, 2), np.repeat(batch, 2)
        pair = np.arange(len(y)).reshape(-1, 2)
        views = np.tile([0, 1], len(y)//2)
    else:
        x, pair = x[:, 1], None
        views = np.ones(len(y), dtype=int)
    counts = Counter(zip(batch, y))
    weights = np.array([1/counts[item] for item in zip(batch, y)])
    weights /= weights.mean()
    preliminary = fit_high_band_logistic(V3, x, y, batch, weights, pair, 1.0)
    estimated = preliminary.decision_function(x)
    for date in np.unique(batch):
        normal = (batch == date) & (y == 0)
        total = weights[normal].sum()
        for view in np.unique(views[normal]):
            group = normal & (views == view)
            threshold = np.quantile(estimated[group], 0.75)
            weights[group & (estimated >= threshold)] *= multiplier
        if total:
            weights[normal] *= total / weights[normal].sum()
    return fit_high_band_logistic(V3, x, y, batch, weights, pair, 1.0)


def model_for(base, expanded, selection, method):
    if method in METHODS[-3:]:
        multiplier = float(method.removeprefix("难正常样本加权"))
        return tuple(hard_normals(base, selection, pos, multiplier) for pos in range(2))
    if method == METHODS[1]:
        return fit_installations(expanded, selection, BY_INSTALLATION, 1.0, 0)[0]
    return fit_installations(base, selection, BY_INSTALLATION, 1.0, 0)[0]


def cutoff(scores, target):
    desc = np.sort(scores)[::-1]
    return np.nextafter(desc[int(len(desc)*target)], np.inf)


def thresholds(base, expanded, available, method, fitted, target):
    pools = ({}, {})
    shifts = ([], [])
    vectors = expanded.x if method == METHODS[1] else base.x
    for batch in np.unique(base.batches[available]):
        cal = available & (base.batches == batch)
        train = training_mask(base, available, cal)
        if len(np.unique(base.y[train])) != 2:
            continue
        inner = model_for(base, expanded, train, method)
        for pos, model in enumerate(inner):
            x = vectors[:, pos]
            labels = base.y[cal]
            if not np.any(labels == 0):
                continue
            if method == METHODS[3]:
                reference = model.decision_function(x[train & (base.y == 0)])
                held_normal = model.decision_function(x[cal & (base.y == 0)])
                shifts[pos].append(cutoff(held_normal, target) - cutoff(reference, target))
            else:
                pools[pos][batch] = (labels, score(model, x[cal]))
    if method == METHODS[3]:
        normal = available & (base.y == 0)
        values = [expit(cutoff(model.decision_function(vectors[normal, i]), target) + max(shifts[i]))
                  for i, model in enumerate(fitted)] if shifts[0] else [0.5, 0.5]
        return values, "训练批次内分位差迁移"
    if pools[0]:
        return [select_threshold(p, target) for p in pools], "按位置训练集留批校准"
    return [0.5, 0.5], "开发默认值"


def compare(base, cache, output, target):
    with np.load(cache, allow_pickle=False) as saved:
        if not np.array_equal(saved["records"], base.ids):
            raise ValueError("时序特征与配对录音编号不一致")
        expanded = replace(base, x=np.concatenate((base.x, saved["modulation"]), axis=2))
    metrics = []
    all_rows = np.ones(len(base.y), dtype=bool)
    for batch in np.unique(base.batches):
        test = base.batches == batch
        train = training_mask(base, all_rows, test)
        for method in METHODS:
            if method == METHODS[2]:
                # The heads expect different input lengths. Use the same cut
                # only, evaluating each head with the features it was fit on.
                original = model_for(base, expanded, train, METHODS[0])
                changed = model_for(base, expanded, train, METHODS[1])
                cuts0, origin = thresholds(base, expanded, train, METHODS[0], original, target)
                cuts1, _ = thresholds(base, expanded, train, METHODS[1], changed, target)
                points0, _, _ = summarize(base, test, batch, method, original, int(train.sum()), cuts0, origin, target)
                points1, _, _ = summarize(expanded, test, batch, method, changed, int(train.sum()), cuts1, origin, target)
                rows = [points0[0], points1[1]]
                values = [score(original[0], base.x[test, 0]), score(changed[1], expanded.x[test, 1])]
            else:
                models = model_for(base, expanded, train, method)
                threshold, source = thresholds(base, expanded, train, method, models, target)
                data = expanded if method == METHODS[1] else base
                rows, _, _ = summarize(data, test, batch, method, models, int(train.sum()), threshold, source, target)
                values = [score(m, data.x[test, pos]) for pos, m in enumerate(models)]
            for row, scores in zip(rows, values, strict=True):
                fpr, recall, _ = roc_curve(base.y[test], scores)
                row["test_roc_recall_at_false_alarm_target"] = float(np.max(recall[fpr <= target]))
            metrics.extend(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, (*METRICS, "test_roc_recall_at_false_alarm_target"), metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("pairs", "previous_features", "quality", "temporal_features", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--false-alarm-target", type=float, default=0.15)
    options = parser.parse_args()
    if not 0 < options.false_alarm_target < 1:
        parser.error("误报目标必须在 0 和 1 之间")
    base = proxy_data(options.pairs, options.previous_features, options.quality)
    compare(base, options.temporal_features, options.output, options.false_alarm_target)
