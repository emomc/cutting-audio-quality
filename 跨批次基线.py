"""Compare two acoustic feature sets with entire acquisition dates held out."""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix


CLASSES = ("正常", "挂渣")
METRIC_COLUMNS = (
    "feature_set", "test_batch", "train_batches", "train_count", "test_count",
    "normal_count", "slag_count", "missed_slag", "false_alarms",
    "accuracy", "balanced_accuracy", "slag_miss_rate", "normal_false_alarm_rate",
)
PREDICTION_COLUMNS = (
    "feature_set", "test_batch", "record_id", "label", "prediction", "slag_probability",
)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(output):
    with (output / "录音级特征.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = [row for row in csv.DictReader(source) if row["label"] in CLASSES]
    if not rows:
        raise ValueError("没有可用于正常/挂渣二分类的录音")
    labels = np.array([int(row["label"] == CLASSES[1]) for row in rows])
    groups = np.array([row["batch"] for row in rows])
    identifiers = np.array([row["record_id"] for row in rows])
    if len(np.unique(identifiers)) != len(rows):
        raise ValueError("录音编号重复")
    metrics, predictions = [], []
    for name, prefixes in (("绝对及相对频带能量", ("absolute_", "relative_")),
                           ("相对频带能量", ("relative_",))):
        columns = [key for key in rows[0] if key.startswith(prefixes)]
        features = np.array([[float(row[key]) for key in columns] for row in rows])
        for group in np.unique(groups):
            test = groups == group
            if len(np.unique(labels[test])) != 2 or len(np.unique(labels[~test])) != 2:
                continue
            model = RandomForestClassifier(
                n_estimators=300, class_weight="balanced", min_samples_leaf=4,
                random_state=42, n_jobs=-1,
            )
            model.fit(features[~test], labels[~test])
            probability = model.predict_proba(features[test])[:, 1]
            predicted = (probability >= 0.5).astype(int)
            tn, fp, fn, tp = map(int, confusion_matrix(labels[test], predicted, labels=[0, 1]).ravel())
            metrics.append({
                "feature_set": name, "test_batch": group,
                "train_batches": "/".join(np.unique(groups[~test])),
                "train_count": int((~test).sum()), "test_count": int(test.sum()),
                "normal_count": tn + fp, "slag_count": fn + tp,
                "missed_slag": fn, "false_alarms": fp,
                "accuracy": round((tn + tp) / int(test.sum()), 6),
                "balanced_accuracy": round((tn / (tn + fp) + tp / (fn + tp)) / 2, 6),
                "slag_miss_rate": round(fn / (fn + tp), 6),
                "normal_false_alarm_rate": round(fp / (tn + fp), 6),
            })
            for ident, label, pred, prob in zip(identifiers[test], labels[test],
                                               predicted, probability, strict=True):
                predictions.append({
                    "feature_set": name, "test_batch": group, "record_id": ident,
                    "label": CLASSES[label], "prediction": CLASSES[pred],
                    "slag_probability": round(float(prob), 6),
                })
    if not metrics:
        raise ValueError("缺少训练和测试均包含两类的留批验证组合")
    write_csv(output / "跨批次基线.csv", METRIC_COLUMNS, metrics)
    write_csv(output / "逐录音预测.csv", PREDICTION_COLUMNS, predictions)
    for row in metrics:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    evaluate(parser.parse_args().output)
