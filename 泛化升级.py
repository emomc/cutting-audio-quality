"""Train and evaluate an acoustic recording classifier by acquisition batch."""

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import wave

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from 切割切片 import MIN_RUN, SAMPLE_RATE, WINDOW, quality_features, write_csv


FEATURE_VERSION = 1
FRAME = SAMPLE_RATE // 50
TAPER = np.hanning(FRAME)
SHORT_FRAME_INPUT = "stable-cut-short-frames"
LABELS = ("正常", "挂渣")
COLUMNS = (
    "method", "batch", "operating_point", "threshold", "train_count", "normal_count",
    "slag_count", "false_alarms", "missed_slag", "false_alarm_rate", "slag_miss_rate",
    "balanced_accuracy", "accuracy", "auc", "partial_auc", "partial_auc_false_alarm_limit",
)
PREDICTIONS = ("method", "batch", "record_id", "label", "score", "prediction", "operating_point")


@dataclass(frozen=True)
class Configuration:
    name: str
    features: str
    estimator: str
    regularization: float = 1.0


BASELINE = Configuration("原版相对频谱", "coarse", "baseline")
HIGH_BAND_LOGISTIC = Configuration("全带与高频分支 Logistic", "spectral", "high_band_logistic", 0.03)
CANDIDATES = (
    Configuration("相对频谱+时序 RF", "temporal", "rf"),
    Configuration("细频谱及动态 RF", "spectral", "rf"),
    Configuration("细频谱及动态 Logistic", "spectral", "logistic", 0.03),
    Configuration("跨批稳定频谱 Logistic", "spectral", "consistent_logistic", 0.03),
    HIGH_BAND_LOGISTIC,
    Configuration("局部频谱及动态 Logistic", "local", "logistic", 0.03),
    Configuration("动态 Logistic", "dynamics", "logistic", 0.03),
    Configuration("粗频谱及动态 SVM", "temporal", "svm", 1.0),
    Configuration("局部频谱及动态 SVM", "local", "svm", 1.0),
    Configuration("细频谱及动态 SVM", "spectral", "svm", 1.0),
)


def read_clips(paths):
    for path in paths:
        with wave.open(str(path), "rb") as reader:
            if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (SAMPLE_RATE, 1, 4):
                raise ValueError(f"{path.name} 需要192 kHz单声道32位PCM切片")
            frames = reader.getnframes()
            payload = reader.readframes(frames)
        if len(payload) != frames * 4 or frames == 0 or frames % (SAMPLE_RATE // 10):
            raise ValueError(f"{path.name} 的PCM数据或100 ms窗口不完整")
        yield np.frombuffer(payload, dtype="<i4")


def short_frame_blocks(pcm, clipped):
    frames = pcm.reshape(-1, FRAME)
    clean = ~clipped.reshape(-1, FRAME).any(axis=1) & (frames != 0).any(axis=1)
    count = int(clean.sum())
    edges = np.flatnonzero(np.diff(np.r_[False, clean, False]))
    starts, ends = edges[::2], edges[1::2]
    minimum = WINDOW * MIN_RUN // FRAME
    if count < minimum or 2 * count < len(clean) or not np.any(ends - starts >= WINDOW // FRAME):
        return [], count
    blocks = [frames[start:end].ravel() for start, end in zip(starts, ends, strict=True)]
    return blocks, count


def features(blocks, *, framewise_coarse=False):
    coarse_windows, shapes, local_shapes, steps, level_steps = [], [], [], [], []
    coarse_frames = []
    for source in blocks:
        if not framewise_coarse:
            coarse_windows.append(source.reshape(-1, SAMPLE_RATE // 10))
        frames = source.astype(np.float64).reshape(-1, FRAME) / 2**31
        frames -= frames.mean(axis=1, keepdims=True)
        power = np.abs(np.fft.rfft(frames * TAPER, axis=1))**2
        bands = power[:, 200:1600].reshape(len(power), 35, 40).sum(axis=-1)
        logs = 10 * np.log10(np.maximum(bands, 1e-18))
        level = 10 * np.log10(np.maximum(bands.sum(axis=1), 1e-18))
        if framewise_coarse:
            wide = bands.reshape(len(bands), 7, 5).sum(axis=-1)
            coarse_frames.append(10 * np.log10(np.maximum(wide, 1e-18)) - level[:, None])
        shapes.append(logs - level[:, None])
        padded = np.pad(logs, ((0, 0), (2, 2)), mode="edge")
        smooth = sum(padded[:, i:i+35] for i in range(5)) / 5
        local_shapes.append(logs - smooth)
        steps.append(np.abs(np.diff(logs, axis=0)))
        level_steps.append(np.abs(np.diff(level)))
    if not shapes:
        raise ValueError("缺少通过削波检查的稳定切割段")
    if framewise_coarse:
        lower, median, upper = np.percentile(np.concatenate(coarse_frames), [25, 50, 75], axis=0)
        coarse = np.column_stack((median, upper - lower)).ravel()
    else:
        wide_stats = quality_features(np.concatenate(coarse_windows))
        coarse = np.array([value for key, value in wide_stats.items() if key.startswith("relative_")])
    shape = np.concatenate(shapes)
    local = np.concatenate(local_shapes)
    step = np.concatenate(steps)
    level_step = np.concatenate(level_steps)
    percentiles = np.percentile(shape, [10, 50, 90], axis=0)
    dynamics = np.r_[percentiles[2] - percentiles[0], np.median(step, axis=0),
                     np.percentile(step, 90, axis=0), np.percentile(level_step, [50, 90])]
    local_features = np.r_[np.median(local, axis=0), dynamics]
    return {
        "coarse": coarse,
        "dynamics": dynamics,
        "local": local_features,
        "temporal": np.r_[coarse, dynamics],
        "spectral": np.r_[coarse, percentiles[1], local_features],
    }


def read_dataset(source):
    by_record = defaultdict(list)
    metadata = {}
    with (source / "切片清单.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["label"] not in LABELS:
                continue
            record = row["record_id"]
            info = (row["batch"], row["label"], row["wav_member"])
            if metadata.setdefault(record, info) != info:
                raise ValueError(f"{record} 的切片归属不一致")
            by_record[record].append(source / row["clip_path"])
    vectors = defaultdict(list)
    for index, (record, paths) in enumerate(by_record.items(), 1):
        for key, vector in features(read_clips(paths)).items():
            vectors[key].append(vector)
        if index % 100 == 0:
            print(f"已提取 {index}/{len(by_record)} 条录音的特征", flush=True)
    batches = np.array([metadata[record][0] for record in by_record])
    labels = np.array([int(metadata[record][1] == LABELS[1]) for record in by_record])
    return {key: np.stack(values) for key, values in vectors.items()}, labels, batches, np.array(list(by_record))



def fit_consistent_logistic(config, x, y, groups, weights, pairs=None, strength=0.0):
    scaler = StandardScaler().fit(x, sample_weight=weights)
    standardized = scaler.transform(x)
    effects = []
    for group in np.unique(groups):
        in_group = groups == group
        if len(np.unique(y[in_group])) < 2:
            continue
        medians = [np.median(standardized[in_group & (y == label)], axis=0) for label in (0, 1)]
        effects.append(medians[1] - medians[0])
    # An effect counts only where the direction agrees across comparable training batches.
    if effects:
        effects = np.stack(effects)
        magnitude = np.maximum(0, effects.min(axis=0)) + np.maximum(0, -effects.max(axis=0))
        weighting = np.clip(np.sqrt((magnitude + 0.05) / (np.median(magnitude) + 0.05)), 0.05, 5)
    else:
        weighting = np.ones(x.shape[1])
    design = standardized * weighting
    transform = None
    if pairs is not None and strength > 0:
        first, second = np.asarray(pairs).T
        differences = design[first] - design[second]
        pair_weights = (weights[first] + weights[second]) / 2
        differences *= np.sqrt(pair_weights / pair_weights.sum())[:, None]
        _, singular, directions = np.linalg.svd(differences, full_matrices=False)
        shrinkage = 1 / np.sqrt(1 + strength * singular**2) - 1
        # Scaling the design gives the usual L2 objective an additional
        # penalty on squared score differences for views of the same cut.
        transform = np.eye(design.shape[1]) + (directions.T * shrinkage) @ directions
        design = design @ transform
    model = LogisticRegression(C=config.regularization, max_iter=1000)
    model.fit(design, y, sample_weight=weights)
    if transform is not None:
        model.coef_ = model.coef_ @ transform
    model.coef_ *= weighting
    return make_pipeline(scaler, model)



def fit_high_band_logistic(config, x, y, groups, weights, pairs=None, strength=0.0):
    # The existing spectrum contains 14 coarse features followed by 35 median
    # and 35 local-contrast bands, in 2 kHz steps from 10 to 80 kHz.
    high_columns = np.r_[np.arange(39, 49), np.arange(74, 84)]
    wide = fit_consistent_logistic(config, x, y, groups, weights, pairs, strength)
    narrow = fit_consistent_logistic(config, x[:, high_columns], y, groups, weights, pairs, strength)
    wide_scaler, wide_logistic = (step for _, step in wide.steps)
    narrow_scaler, narrow_logistic = (step for _, step in narrow.steps)
    # Combine the branch decision scores in the wide input coordinate system.
    wide_logistic.coef_ *= 0.5
    wide_logistic.intercept_ *= 0.5
    high_coef = narrow_logistic.coef_[0] / narrow_scaler.scale_
    wide_logistic.coef_[0, high_columns] += 0.5 * high_coef * wide_scaler.scale_[high_columns]
    offset = high_coef @ (wide_scaler.mean_[high_columns] - narrow_scaler.mean_)
    wide_logistic.intercept_ += 0.5 * (narrow_logistic.intercept_ + offset)
    return wide


def fit(config, x, y, groups, *, pairs=None, strength=0.0):
    if config.estimator in ("baseline", "rf"):
        model = RandomForestClassifier(n_estimators=300, min_samples_leaf=4, random_state=42,
                                       n_jobs=4, class_weight="balanced" if config.estimator=="baseline" else None)
    elif config.estimator in ("logistic", "consistent_logistic", "high_band_logistic"):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=config.regularization, max_iter=1000))
    else:
        model = make_pipeline(StandardScaler(), SVC(C=config.regularization))
    if config.estimator == "baseline":
        return model.fit(x, y)
    counts = Counter(zip(groups, y))
    weights = np.array([1 / counts[item] for item in zip(groups, y)])
    weights /= weights.mean()
    if config.estimator == "high_band_logistic":
        return fit_high_band_logistic(config, x, y, groups, weights, pairs, strength)
    if config.estimator == "consistent_logistic":
        return fit_consistent_logistic(config, x, y, groups, weights, pairs, strength)
    if config.estimator == "rf":
        return model.fit(x, y, sample_weight=weights)
    key = model.steps[-1][0]
    return model.fit(x, y, **{f"{key}__sample_weight": weights})


def score(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    decision = model.decision_function(x)
    return 1 / (1 + np.exp(-decision))


def held_out_scores(config, x, y, batches):
    results = {}
    for batch in np.unique(batches):
        test = batches == batch
        model = fit(config, x[~test], y[~test], batches[~test])
        results[batch] = (y[test], score(model, x[test]))
    return results


def false_alarm_threshold(normal_scores, target):
    scores = np.sort(normal_scores)[::-1]
    if len(scores) == 0:
        raise ValueError("缺少正常校准样本")
    return float(np.nextafter(scores[int(np.floor(len(scores) * target))], np.inf))


def select_threshold(scores, target):
    return max(false_alarm_threshold(values[y == 0], target) for y, values in scores.values())


def rank(scores):
    aucs = [roc_auc_score(y, s) for y, s in scores.values()]
    return min(aucs), float(np.mean(aucs))


def record_point(name, batch, point, threshold, y, scores, records, train_count, target):
    predicted = scores >= threshold
    normal = y == 0
    slag = ~normal
    fp = int(np.sum(predicted & normal))
    fn = int(np.sum(~predicted & slag))
    fpr = fp / int(normal.sum())
    fnr = fn / int(slag.sum())
    return {
        "method": name, "batch": batch, "operating_point": point, "threshold": format(threshold, ".17g"),
        "train_count": train_count, "normal_count": int(normal.sum()), "slag_count": int(slag.sum()),
        "false_alarms": fp, "missed_slag": fn, "false_alarm_rate": fpr, "slag_miss_rate": fnr,
        "balanced_accuracy": 1 - (fpr + fnr) / 2, "accuracy": 1 - (fp + fn) / len(y),
        "auc": roc_auc_score(y, scores), "partial_auc_false_alarm_limit": target,
        "partial_auc": roc_auc_score(y, scores, max_fpr=target) if target > 0 else "",
    }, [
        {"method": name, "batch": batch, "record_id": record, "label": LABELS[actual],
         "score": format(value, ".17g"), "prediction": LABELS[decision], "operating_point": point}
        for record, actual, value, decision in zip(records, y, scores, predicted.astype(int), strict=True)
    ]


def evaluate(options):
    x, y, groups, ids = read_dataset(options.source)
    configs = (BASELINE, *CANDIDATES)
    metrics, predictions, selections = [], [], []
    for batch in np.unique(groups):
        test = groups == batch
        fitting = ~test
        scores_by_config = {
            c: held_out_scores(c, x[c.features][fitting], y[fitting], groups[fitting]) for c in configs
        }
        chosen = max(CANDIDATES, key=lambda c: rank(scores_by_config[c]))
        selections.append({"batch": str(batch), "selected": chosen.name,
                           "inner_worst_auc": rank(scores_by_config[chosen])[0]})
        for config in configs:
            data = x[config.features]
            model = fit(config, data[fitting], y[fitting], groups[fitting])
            scores = score(model, data[test])
            names = [config.name, "内层选型"] if config == chosen else [config.name]
            for name in names:
                operating = {
                    "默认阈值": 0.5,
                    "开发集误报上限": select_threshold(scores_by_config[config], options.false_alarm_target),
                }
                for point, threshold in operating.items():
                    row, per_file = record_point(name, batch, point, threshold, y[test], scores,
                                                 ids[test], int(fitting.sum()), options.false_alarm_target)
                    metrics.append(row)
                    predictions.extend(per_file)
        print(f"留出批次 {batch}，内层选择 {chosen.name}", flush=True)
    options.output.mkdir(parents=True, exist_ok=True)
    write_csv(options.output / "跨批验证.csv", COLUMNS, metrics)
    write_csv(options.output / "逐录音预测.csv", PREDICTIONS, predictions)
    write_csv(options.output / "内层选型.csv", ("batch", "selected", "inner_worst_auc"), selections)
    np.savez_compressed(options.output / "升级特征矩阵.npz", **x, labels=y, batches=groups, records=ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--false-alarm-target", type=float, default=0.15)
    options = parser.parse_args()
    if not 0 <= options.false_alarm_target < 1:
        parser.error("误报目标必须在 [0, 1) 内")
    evaluate(options)


if __name__ == "__main__":
    main()
