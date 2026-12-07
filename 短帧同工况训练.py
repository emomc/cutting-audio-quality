"""Fit acoustic short-frame models within recorded process settings."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version

from 切割切片 import write_csv
from 泛化模型 import fingerprint, raw_audio
from 泛化升级 import (FEATURE_VERSION, HIGH_BAND_LOGISTIC, LABELS, SHORT_FRAME_INPUT, false_alarm_threshold,
                       features, fit, score, select_threshold)
from 配对数据接入 import (PROCESS_FIELDS, capture_time, check_pairs, check_recording_spans, read_acquisition,
                        recording_spans, shared_recording_limits)
from 频谱分段模型 import SPECTRAL_SEGMENTS, cut_spectra, fit_segments, pack_segments, segment_scores
from 切割质量模型 import (BATCH_STABLE, CROSS_DATE, QUALITY_LABELS, fit_high_frequency, fit_multiclass,
                         fit_stable, high_frequency_scores, multiclass_scores, stable_scores)
from 跨日期校准 import training_clock


CONDITION_FIELDS = ("batch", "installation_id", "head_id", *PROCESS_FIELDS, "gas_pressure_bar")
SHORT_FRAME = "short-frame"


@dataclass
class TrainingData:
    x: np.ndarray
    y: np.ndarray
    batches: np.ndarray
    boards: np.ndarray
    installations: np.ndarray
    conditions: np.ndarray
    available: np.ndarray
    segment_mask: np.ndarray | None
    whole_features: np.ndarray | None = None
    acquisition_days: np.ndarray | None = None


def feature_matrix(vectors):
    width = next((len(vector) for vector in vectors if vector is not None), 0)
    return np.stack([vector if vector is not None else np.full(width, np.nan) for vector in vectors])


def collect(entries, *, segmented=False, stable=False):
    limits = shared_recording_limits(entries)
    qc, vectors, spectra, groups = [], [], [], []
    dates = [capture_time(entry.raw["acquired_at"]).date().isoformat() if entry.raw["acquired_at"] else ""
             for entry in entries]
    for entry, date in zip(entries, dates, strict=True):
        _, short, windows, status = raw_audio(entry, limits, include_peak_windows=segmented)
        vector = None
        whole = None
        if short:
            if segmented:
                whole, vector = cut_spectra(short, windows)
            else:
                vector = features(short, framewise_coarse=True)[HIGH_BAND_LOGISTIC.features]
        vectors.append(vector)
        if stable:
            spectra.append(whole)
        groups.append((date, *(entry.raw[key] for key in CONDITION_FIELDS)))
        qc.append({
            **{k: entry.raw[k] for k in ("board_id", "cut_id", "physical_cut_id", "label", "wav_path",
                                         *CONDITION_FIELDS)},
            "record_id": entry.id, "acquisition_date": date, **status,
        })
    available = np.array([vector is not None and bool(entry.raw["gas_pressure_bar"])
                          for vector, entry in zip(vectors, entries, strict=True)])
    if segmented:
        x, segment_mask = pack_segments(vectors)
    else:
        x = feature_matrix(vectors)
        segment_mask = None
    labels = QUALITY_LABELS if stable else LABELS
    data = TrainingData(
        x=x, y=np.array([labels.index(entry.raw["label"]) for entry in entries]),
        batches=np.array([entry.raw["batch"] for entry in entries]),
        boards=np.array([entry.raw["board_id"] for entry in entries]),
        installations=np.array([entry.raw["installation_id"] for entry in entries]),
        conditions=np.unique(np.array(groups), axis=0, return_inverse=True)[1].reshape(-1),
        available=available, segment_mask=segment_mask,
        whole_features=feature_matrix(spectra) if stable else None,
        acquisition_days=np.array(dates) if all(dates) else None,
    )
    return data, qc


def matched_training(data, available, defect=1):
    usable = available & data.available & ((data.y == 0) | (data.y == defect))
    groups = data.conditions[usable]
    normal = set(groups[data.y[usable] == 0])
    damaged = set(groups[data.y[usable] == defect])
    return usable & np.isin(data.conditions, sorted(normal & damaged))


def validation_folds(data, selected):
    dates = data.acquisition_days if data.acquisition_days is not None else data.batches
    groups = dates if len(np.unique(dates[selected])) > 1 else data.boards
    for key in np.unique(groups[selected]):
        validation = selected & (groups == key)
        train = selected & (groups != key) & ~np.isin(data.boards, data.boards[validation])
        if np.any(data.y[validation] == 0):
            yield str(key), train, validation


def fit_candidate(data, selected, target, defect=1, *, algorithm=SHORT_FRAME):
    labels = (data.y == defect).astype(int)
    dates = data.acquisition_days if data.acquisition_days is not None else data.batches
    if algorithm == CROSS_DATE:
        def fit_subset(rows):
            return fit_high_frequency(data.x[rows], labels[rows], dates[rows])

        def score_subset(model, rows):
            return high_frequency_scores(model, data.x[rows])
    elif data.whole_features is not None:
        def fit_subset(rows):
            return fit_stable(data.whole_features[rows], data.x[rows], data.segment_mask[rows],
                              labels[rows], dates[rows], data.conditions[rows])

        def score_subset(model, rows):
            return stable_scores(model, data.whole_features[rows], data.x[rows], data.segment_mask[rows])
    elif data.segment_mask is None:
        def fit_subset(rows):
            return fit(HIGH_BAND_LOGISTIC, data.x[rows], labels[rows], data.conditions[rows])

        def score_subset(model, rows):
            return score(model, data.x[rows])
    else:
        def fit_subset(rows):
            return fit_segments(data.x[rows], data.segment_mask[rows], labels[rows], dates[rows])

        def score_subset(model, rows):
            return segment_scores(model, data.x[rows], data.segment_mask[rows])

    model = fit_subset(selected)
    controls = {}
    for key, train, validation in validation_folds(data, selected):
        train = matched_training(data, train, defect)
        if not np.any(train):
            continue
        fold = fit_subset(train)
        controls[key] = (labels[validation], score_subset(fold, validation))
    if controls:
        threshold = select_threshold(controls, target)
        threshold_source = "训练集留组校准"
    elif data.whole_features is not None or algorithm == CROSS_DATE:
        threshold = false_alarm_threshold(score_subset(model, selected & (labels == 0)), target)
        threshold_source = "训练正常分数，待独立校准"
    else:
        threshold = 0.5
        threshold_source = "开发默认值，待独立校准"
    return {
        "model": model,
        "development_threshold": threshold,
        "threshold_source": threshold_source,
        "training_recordings": int(selected.sum()),
        "threshold_groups": sorted(controls),
    }


def fit_quality_heads(data, selections, target):
    labels = (QUALITY_LABELS[0], *(QUALITY_LABELS[defect] for defect in selections))
    if len(selections) == 1:
        defect, selected = next(iter(selections.items()))
        fitted = fit_candidate(data, selected, target, defect)
        return {"defect_models": {QUALITY_LABELS[defect]: fitted}, "supported_labels": labels,
                "development_threshold": 0.0}

    selected = np.any(list(selections.values()), axis=0)
    dates = data.acquisition_days if data.acquisition_days is not None else data.batches

    def fit_subset(rows):
        return fit_multiclass(data.whole_features[rows], data.y[rows], dates[rows])

    model = fit_subset(selected)
    controls = {}
    for key, train, validation in validation_folds(data, selected):
        matched = [matched_training(data, train, defect) for defect in selections]
        if not all(np.any(rows) for rows in matched):
            continue
        fold = fit_subset(np.any(matched, axis=0))
        values, _, _ = multiclass_scores(fold, data.whole_features[validation])
        controls[key] = ((data.y[validation] != 0).astype(int), values)
    if controls:
        cutoff = select_threshold(controls, target)
        source = "训练集留组校准"
    else:
        values, _, _ = multiclass_scores(model, data.whole_features[selected & (data.y == 0)])
        cutoff = false_alarm_threshold(values, target)
        source = "训练正常分数，待独立校准"
    return {"multiclass_model": model, "supported_labels": labels, "development_threshold": cutoff,
            "threshold_source": source, "threshold_groups": sorted(controls)}


def coverage(data, qc, selected, requested=LABELS[1:]):
    cohorts = defaultdict(list)
    for index, row in enumerate(qc):
        if row["label"] != LABELS[0] and row["label"] not in requested:
            row["training_status"] = "该类别未列入本轮训练"
        elif not row["gas_pressure_bar"]:
            row["training_status"] = "缺气压记录"
        elif not data.available[index]:
            row["training_status"] = "短帧不足"
        elif not selected[index]:
            row["training_status"] = "本工况缺少已质检的正常与缺陷对照"
        else:
            row["training_status"] = "参与训练"
        cohorts[data.conditions[index]].append(index)
    points = []
    for indices in cohorts.values():
        n0 = sum(int(data.available[i] and data.y[i] == 0) for i in indices)
        n1 = sum(int(data.available[i] and data.y[i] == 1) for i in indices)
        points.append({
            **{key: qc[indices[0]][key] for key in CONDITION_FIELDS},
            "acquisition_date": qc[indices[0]]["acquisition_date"],
            "source_recordings": len(indices), "usable_normal": n0, "usable_slag": n1,
            "used_for_training": sum(int(selected[i]) for i in indices),
            "training_boards": len({data.boards[i] for i in indices if selected[i]}),
        })
        if data.whole_features is not None:
            points[-1].update({
                f"usable_{label}": sum(int(data.available[i] and data.y[i] == k) for i in indices)
                for k, label in enumerate(QUALITY_LABELS[2:], 2)
            })
    return points


def train(manifest, output, target, *, single_only=False, algorithm=SHORT_FRAME, requested_defects=()):
    stable = algorithm == BATCH_STABLE
    if requested_defects and not stable:
        raise ValueError("指定训练类别时使用 batch-stable 算法")
    requested = tuple(dict.fromkeys(requested_defects or LABELS[1:]))
    all_entries = read_acquisition(manifest, labels=QUALITY_LABELS if single_only else LABELS,
                                   allow_adaptation=single_only)
    if single_only and any(entry.raw["pairing_mode"] != "single" for entry in all_entries):
        raise ValueError("请使用单传感器采集清单，每条实物切割登记一路录音")
    check_pairs(all_entries, fixed_training_positions=False)
    entries = [entry for entry in all_entries if entry.raw["role"] == "train"]
    if not entries:
        raise ValueError("采集清单未登记训练录音")
    if not stable and any(entry.raw["label"] not in LABELS for entry in entries):
        raise ValueError("多缺陷训练需要 batch-stable，单缺陷基线只训练正常和挂渣")
    segmented = stable or algorithm == SPECTRAL_SEGMENTS
    data, quality = collect(entries, segmented=segmented, stable=stable)
    defects = sorted(QUALITY_LABELS.index(label) for label in requested)
    selections = {k: matched_training(data, data.available, k) for k in defects}
    selections = {k: use for k, use in selections.items() if np.any(use)}
    selected = np.any(list(selections.values()), axis=0) if selections else np.zeros(len(entries), bool)
    points = coverage(data, quality, selected, requested)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "训练覆盖.csv", tuple(points[0]), points)
    write_csv(output / "训练逐条质检.csv", tuple(quality[0]), quality)
    if not np.any(selected):
        raise ValueError("未找到同一记录工况的合格正常和缺陷对照样本，见训练覆盖.csv")
    defaults = {
        "feature_version": FEATURE_VERSION, "features": HIGH_BAND_LOGISTIC.features, "model_input": SHORT_FRAME_INPUT,
        "sklearn_version": sklearn_version, "false_alarm_target": target,
        "scoring_mode": algorithm if segmented or algorithm == CROSS_DATE else "whole",
        "training_batches": sorted(set(data.batches)), "training_boards": sorted(set(data.boards)),
        "training_installations": sorted(set(data.installations[selected])),
        "training_recordings": int(selected.sum()), "manifest_sha256": fingerprint(manifest),
        "data_scope": "记录工况匹配的现场切割录音",
        **training_clock(entries),
    }
    if single_only:
        fitted = [entry for entry, use in zip(entries, selected, strict=True) if use]
        spans = recording_spans(fitted)
        if len(spans) != len(fitted):
            raise ValueError("有已纳入训练的 WAV 无法读取，未能核验训练录音的独立性")
        check_recording_spans(spans)
        defaults["training_audio_spans"] = spans
    if stable:
        shared = fit_quality_heads(data, selections, target)
        local = {}
        for position in defaults["training_installations"]:
            here = {k: use & (data.installations == position) for k, use in selections.items()}
            local[position] = fit_quality_heads(data, {k: use for k, use in here.items() if np.any(use)}, target)
        print("共享模型支持：" + "、".join(shared["supported_labels"]))
        missing = [QUALITY_LABELS[k] for k in defects if k not in selections]
        if missing:
            print("缺同工况对照，待补采：" + "、".join(missing))
    else:
        shared = fit_candidate(data, selected, target, algorithm=algorithm)
        local = {position: fit_candidate(data, selected & (data.installations == position), target,
                                          algorithm=algorithm)
                 for position in defaults["training_installations"]}
    suffix = {BATCH_STABLE: "综合", SPECTRAL_SEGMENTS: "频谱分段", CROSS_DATE: "跨日期"}.get(algorithm, "短帧")
    shared_name, local_name = f"同工况共享{suffix}", f"同工况分安装{suffix}"
    joblib.dump({**defaults, **shared, "method": shared_name}, output / f"{shared_name}.joblib")
    joblib.dump({**defaults, "method": local_name, "models_by_installation": local},
                output / f"{local_name}.joblib")
    print(f"训练使用 {int(selected.sum())}/{len(entries)} 条录音，采集配置 {len(local)} 套")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--false-alarm-target", type=float, default=0.15)
    args = parser.parse_args()
    if not 0 < args.false_alarm_target < 1:
        parser.error("误报目标须处于 0 和 1 之间")
    train(args.manifest, args.output, args.false_alarm_target)
