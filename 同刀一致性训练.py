"""Train one classifier for both views, with an optional same-cut logit penalty."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.metrics import roc_auc_score

from 切割切片 import WINDOW, MIN_RUN
from 泛化模型 import read_rows
from 泛化升级 import (CANDIDATES, FEATURE_VERSION, LABELS, features, fit, read_clips,
                       score, select_threshold, write_csv)


V3 = next(c for c in CANDIDATES if c.estimator == "high_band_logistic")
METHODS = ("第三版", "两路混合训练", "同刀一致性训练")
BY_INSTALLATION = "按安装位置建模"
METRICS = ("batch", "method", "position", "training_cuts", "paired_test_cuts", "source_cuts",
           "paired_coverage", "normal_count", "slag_count", "source_normal_count", "source_slag_count",
           "auc", "partial_auc", "false_alarm_target", "threshold", "threshold_source", "false_alarms",
           "missed_slag", "false_alarm_rate", "slag_miss_rate")
GAPS = ("batch", "method", "paired_test_cuts", "mean_abs_logit_gap",
        "mean_abs_score_gap", "decision_disagreements")
PREDICTIONS = ("batch", "method", "cut_id", "label", "position", "score", "prediction")


@dataclass
class Dataset:
    x: np.ndarray
    y: np.ndarray
    batches: np.ndarray
    ids: np.ndarray
    boards: np.ndarray | None
    positions: tuple[str, str]
    totals: Counter
    # Proxy experiments retain V3's established single-channel training pool.
    history: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


def proxy_data(pairs, archive_features, quality_path):
    with np.load(pairs, allow_pickle=False) as rows:
        x = np.stack((rows["channel0"], rows["channel1"]), axis=1)
        y, batches, ids = (rows[k] for k in ("labels", "batches", "records"))
    with np.load(archive_features, allow_pickle=False) as rows:
        history = tuple(rows[k] for k in (V3.features, "labels", "batches"))
    quality = {row["record_id"]: row for row in read_rows(quality_path)
               if row["label"] in LABELS and row["core_windows"]}
    if len(set(ids)) != len(ids):
        raise ValueError("双声道清单的原始切割编号重复")
    for ident, label, group in zip(ids, y, batches, strict=True):
        if (quality[ident]["batch"], quality[ident]["label"]) != (group, LABELS[label]):
            raise ValueError(f"双声道记录 {ident} 与质检清单不一致")
    totals = Counter((row["batch"], LABELS.index(row["label"])) for row in quality.values())
    return Dataset(x, y, batches, ids, None, ("ch0", "ch1"), totals, history)



def aligned_views(pair):
    views = []
    for leg in pair:
        ordered = sorted(leg)
        if any(hi > nxtlo for (_, hi, _), (nxtlo, _, _) in zip(ordered, ordered[1:])):
            raise ValueError("同一位置的稳定切片时间重叠")
        views.append([(a, b, read_segment(path, b-a)) for a, b, path in ordered])
    aligned = [[], []]
    for a, b, first in views[0]:
        for c, d, second in views[1]:
            lo, hi = max(a, c), min(b, d)
            if hi - lo >= WINDOW * MIN_RUN:
                aligned[0].append(first[lo-a:hi-a])
                aligned[1].append(second[lo-c:hi-c])
    return aligned


def read_segment(path, expected):
    (waveform,) = read_clips([path])
    if len(waveform) != expected:
        raise ValueError(f"切片 {path.name} 的样本数与清单不一致")
    return waveform


def measured_data(manifest):
    pairs, identities, owned = defaultdict(lambda: defaultdict(list)), {}, {}
    for row in read_rows(manifest):
        cut = row["cut_id"].strip()
        pos = row["installation_id"].strip()
        batch, board, physical, label = (row[k].strip() for k in
                                         ("batch", "board_id", "physical_cut_id", "label"))
        if not all((cut, pos, batch, board, physical)) or label not in LABELS:
            raise ValueError("配对训练清单缺少批次、板号、位置、实物切割号或有效标签")
        if row["pairing_mode"] != "simultaneous":
            raise ValueError("一致性训练样本须由同一刀同步采集")
        ident = (batch, board, physical, LABELS.index(label))
        if identities.setdefault(cut, ident) != ident:
            raise ValueError(f"配对 {cut} 的实物切割身份或标签冲突")
        files = pairs[cut][pos]
        if row["clip_path"]:
            path = (manifest.parent / row["clip_path"]).resolve()
            if path in owned:
                raise ValueError(f"训练切片 {path.name} 被重复登记")
            owned[path] = (cut, pos)
            origin = int(row["alignment_origin_sample"])
            left = int(row["clip_start_sample"]) - origin
            right = int(row["clip_end_sample_exclusive"]) - origin
            if not (origin >= 0 and 0 <= left < right and left % WINDOW == right % WINDOW == 0):
                raise ValueError(f"切片 {path.name} 的同步相对时间无效")
            files.append((left, right, path))
    positions = tuple(sorted({pos for pair in pairs.values() for pos in pair}))
    if len(positions) != 2:
        raise ValueError("配对训练清单必须有两个安装位置")
    totals, x, y, groups, ids, boards = Counter(), [], [], [], [], []
    physical_ids = set()
    for cut, pair in pairs.items():
        batch, board, physical, label = identities[cut]
        physical_key = (batch, physical)
        if physical_key in physical_ids:
            raise ValueError(f"同一实物切割 {physical} 进入多个配对")
        physical_ids.add(physical_key)
        if set(pair) != set(positions):
            raise ValueError(f"配对 {cut} 缺一个安装位置，缺合格音频时可以留空路径")
        totals[(batch, label)] += 1
        if not all(pair.values()):
            continue
        aligned = aligned_views([pair[pos] for pos in positions])
        if not aligned[0]:
            continue
        x.append([features(blocks)[V3.features] for blocks in aligned])
        y.append(label)
        groups.append(batch)
        ids.append(cut)
        boards.append(board)
    if not x:
        raise ValueError("没有两个安装位置均合格的实物切割")
    return Dataset(np.asarray(x), np.asarray(y), np.asarray(groups), np.asarray(ids),
                   np.asarray(boards), positions, totals)


def fit_for(data, selected, method, strength):
    x, y, g = data.x[selected], data.y[selected], data.batches[selected]
    if set(y) != {0, 1}:
        raise ValueError("一致性训练需要有效的正常和挂渣样本")
    if method == METHODS[0]:
        if data.history is not None:
            previous, labels, dates = data.history
            select = np.isin(dates, np.unique(g))
            return fit(V3, previous[select], labels[select], dates[select]), int(select.sum())
        return fit(V3, x[:, 0], y, g), len(y)
    pair_indices = np.arange(2 * len(y)).reshape(-1, 2)
    return fit(V3, x.reshape(-1, x.shape[-1]), np.repeat(y, 2), np.repeat(g, 2),
               pairs=pair_indices, strength=strength if method == METHODS[2] else 0.0), len(y)


def training_mask(data, available, test):
    train = available & ~np.isin(data.batches, data.batches[test])
    if data.boards is not None:
        train &= ~np.isin(data.boards, data.boards[test])
    return train


def development_threshold(data, available, method, strength, target):
    controls = {}
    for batch in np.unique(data.batches[available]):
        test = available & (data.batches == batch)
        train = training_mask(data, available, test)
        if len(np.unique(data.y[train])) != 2:
            continue
        model, _ = fit_for(data, train, method, strength)
        for position in range(2):
            y = data.y[test]
            if np.any(y == 0):
                controls[(batch, position)] = (y, score(model, data.x[test, position]))
    if controls:
        return select_threshold(controls, target), "训练批次内整批校准"
    return 0.5, "开发默认值，待独立校准"


def summarize(data, test, batch, method, model, trained, threshold, threshold_source, target):
    y = data.y[test]
    estimators = model if isinstance(model, tuple) else (model, model)
    cutoffs = np.broadcast_to(threshold, (2,))
    logit = np.column_stack([m.decision_function(data.x[test, i]) for i, m in enumerate(estimators)])
    scores = np.column_stack([score(m, data.x[test, i]) for i, m in enumerate(estimators)])
    decisions = scores >= cutoffs
    gaps = {
        "batch": batch, "method": method, "paired_test_cuts": len(y),
        "mean_abs_logit_gap": np.mean(np.abs(logit[:, 0] - logit[:, 1])),
        "mean_abs_score_gap": np.mean(np.abs(scores[:, 0] - scores[:, 1])),
        "decision_disagreements": int(np.sum(decisions[:, 0] != decisions[:, 1])),
    }
    normal, slag = y == 0, y == 1
    n0, n1 = int(normal.sum()), int(slag.sum())
    source0, source1 = data.totals[(batch, 0)], data.totals[(batch, 1)]
    metrics, predictions = [], []
    for i, name in enumerate(data.positions):
        fp, fn = int(np.sum(decisions[normal, i])), int(np.sum(~decisions[slag, i]))
        metrics.append({
            "batch": batch, "method": method, "position": name, "training_cuts": trained,
            "paired_test_cuts": len(y), "source_cuts": source0 + source1,
            "paired_coverage": len(y)/(source0+source1), "normal_count": n0, "slag_count": n1,
            "source_normal_count": source0, "source_slag_count": source1,
            "auc": roc_auc_score(y, scores[:, i]) if n0 and n1 else "",
            "partial_auc": roc_auc_score(y, scores[:, i], max_fpr=target) if n0 and n1 else "",
            "threshold": format(cutoffs[i], ".17g"), "threshold_source": threshold_source,
            "false_alarm_target": target, "false_alarms": fp, "missed_slag": fn,
            "false_alarm_rate": fp/n0 if n0 else "", "slag_miss_rate": fn/n1 if n1 else "",
        })
        predictions.extend({
            "batch": batch, "method": method, "cut_id": cut, "label": LABELS[label],
            "position": name, "score": format(value, ".17g"), "prediction": LABELS[int(decision)],
        } for cut, label, value, decision in zip(data.ids[test], y, scores[:, i], decisions[:, i], strict=True))
    return metrics, gaps, predictions


def run(data, output, strength, target):
    output.mkdir(parents=True, exist_ok=True)
    all_samples = np.ones(len(data.y), dtype=bool)
    boards = np.unique(data.boards).tolist() if data.boards is not None else []
    metrics, pairs, predictions = [], [], []
    for batch in np.unique(data.batches):
        test = data.batches == batch
        train = training_mask(data, all_samples, test)
        if len(np.unique(data.y[train])) != 2:
            continue
        for method in METHODS:
            model, count = fit_for(data, train, method, strength)
            threshold, origin = development_threshold(data, train, method, strength, target)
            table, gap, scored = summarize(data, test, batch, method, model, count, threshold, origin, target)
            metrics.extend(table)
            pairs.append(gap)
            predictions.extend(scored)
    write_csv(output/"配对留批对照.csv", METRICS, metrics)
    write_csv(output/"同刀分差.csv", GAPS, pairs)
    write_csv(output/"配对逐刀预测.csv", PREDICTIONS, predictions)
    for method, filename in zip(METHODS, ("第三版对照.joblib", "两路混训.joblib", "同刀一致性.joblib"), strict=True):
        model, count = fit_for(data, all_samples, method, strength)
        threshold, origin = development_threshold(data, all_samples, method, strength, target)
        joblib.dump({
            "model": model, "method": method, "features": V3.features,
            "feature_version": FEATURE_VERSION, "sklearn_version": sklearn_version,
            "development_threshold": threshold, "threshold_source": origin,
            "false_alarm_target": target, "training_batches": np.unique(data.batches).tolist(),
            "training_boards": boards, "data_scope": "实测双高度" if boards else "同刀双声道开发代理",
            "consistency_strength": strength if method == METHODS[2] else 0.0,
            "training_cuts": count,
        }, output/filename)
    print(f"合格配对 {len(data.y)}，标注候选 {sum(data.totals.values())}，留批结果 {len(metrics)} 行")



def fit_installations(data, selected, method, strength, reference_index):
    if method != BY_INSTALLATION:
        model, count = fit_for(data, selected, method, strength)
        return (model, model), count
    shared, count = fit_for(data, selected, METHODS[2], strength)
    other = 1-reference_index
    local = fit(V3, data.x[selected, other], data.y[selected], data.batches[selected])
    return ((shared, local) if reference_index == 0 else (local, shared)), count


def installation_thresholds(data, available, method, strength, reference_index, target):
    calibration = ({}, {})
    for batch in np.unique(data.batches[available]):
        test = available & (data.batches == batch)
        train = training_mask(data, available, test)
        if len(np.unique(data.y[train])) != 2 or not np.any(data.y[test] == 0):
            continue
        models, _ = fit_installations(data, train, method, strength, reference_index)
        for i, model in enumerate(models):
            calibration[i][batch] = (data.y[test], score(model, data.x[test, i]))
    if calibration[0]:
        return [select_threshold(c, target) for c in calibration], "按位置训练集留批校准"
    return [0.5, 0.5], "开发默认值，待独立校准"


def run_by_installation(data, output, strength, target, reference):
    if reference not in data.positions:
        raise ValueError("请明确指定标准安装位置：" + "、".join(data.positions))
    index = data.positions.index(reference)
    output.mkdir(parents=True, exist_ok=True)
    all_rows = np.ones(len(data.y), dtype=bool)
    metrics, gaps, predictions = [], [], []
    for batch in np.unique(data.batches):
        test = data.batches == batch
        train = training_mask(data, all_rows, test)
        if len(np.unique(data.y[train])) != 2:
            continue
        for method in (*METHODS, BY_INSTALLATION):
            models, count = fit_installations(data, train, method, strength, index)
            thresholds, origin = installation_thresholds(data, train, method, strength, index, target)
            report, gap, scored = summarize(data, test, batch, method, models, count, thresholds, origin, target)
            metrics.extend(report)
            gaps.append(gap)
            predictions.extend(scored)
    write_csv(output/"按位置留批对照.csv", METRICS, metrics)
    write_csv(output/"同刀分差.csv", GAPS, gaps)
    write_csv(output/"按位置逐刀预测.csv", PREDICTIONS, predictions)
    models, count = fit_installations(data, all_rows, BY_INSTALLATION, strength, index)
    thresholds, origin = installation_thresholds(data, all_rows, BY_INSTALLATION, strength, index, target)
    boards = np.unique(data.boards).tolist() if data.boards is not None else []
    joblib.dump({
        "models_by_installation": {pos: {"model": m, "development_threshold": limit}
                                   for pos, m, limit in zip(data.positions, models, thresholds, strict=True)},
        "method": BY_INSTALLATION, "features": V3.features, "reference_installation": reference,
        "feature_version": FEATURE_VERSION, "sklearn_version": sklearn_version, "threshold_source": origin,
        "false_alarm_target": target, "training_batches": np.unique(data.batches).tolist(),
        "training_boards": boards, "data_scope": "实测双高度" if boards else "同刀双声道开发代理",
        "consistency_strength": strength, "training_cuts": count,
    }, output/"分位置候选模型.joblib")
    print(f"合格配对 {count}，位置 {data.positions}，留批结果 {len(metrics)} 行")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    proxy = commands.add_parser("proxy", help="以历史同刀双声道作为开发代理")
    for field in ("pairs", "previous_features", "quality"):
        proxy.add_argument(field, type=Path)
    physical = commands.add_parser("train", help="用 prepare 生成的配对训练清单训练")
    physical.add_argument("manifest", type=Path)
    for command in (proxy, physical):
        command.add_argument("output", type=Path)
        command.add_argument("--strength", type=float, default=1.0)
        command.add_argument("--false-alarm-target", type=float, default=0.15)
        command.add_argument("--reference-position", help="启用分位置模型，并指定标准安装编号")
    args = parser.parse_args()
    if not np.isfinite(args.strength) or args.strength < 0 or not 0 < args.false_alarm_target < 1:
        parser.error("一致性强度须非负，误报目标须处于 0 和 1 之间")
    data = (proxy_data(args.pairs, args.previous_features, args.quality) if args.mode == "proxy"
            else measured_data(args.manifest))
    if args.reference_position:
        run_by_installation(data, args.output, args.strength, args.false_alarm_target, args.reference_position)
    else:
        run(data, args.output, args.strength, args.false_alarm_target)


if __name__ == "__main__":
    main()
