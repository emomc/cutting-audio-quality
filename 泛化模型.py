"""Export the development model, calibrate a new installation, or score stable clips."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import wave

import joblib
import numpy as np
import sklearn

from 切割切片 import PCM_LIMIT, SAMPLE_RATE, clip_ranges
from 泛化升级 import (BASELINE, CANDIDATES, FEATURE_VERSION, FRAME, LABELS, SHORT_FRAME_INPUT,
                       false_alarm_threshold, features, fit, held_out_scores, read_clips, score,
                       select_threshold, short_frame_blocks, write_csv)
from 配对数据接入 import (HARDWARE_FIELDS, PROCESS_FIELDS, check_pairs, clipped_samples,
                           read_acquisition, sample_region, shared_recording_limits)
from 频谱分段模型 import SPECTRAL_SEGMENTS
from 切割质量模型 import BATCH_STABLE, CROSS_DATE, NORMAL_SPECTRUM


RELEASE_CONFIGS = {c.estimator: c for c in CANDIDATES
                   if c.estimator in ("consistent_logistic", "high_band_logistic")}
POINTS = ("method", "batch", "reference_number", "reference_count", "threshold",
          "normal_count", "slag_count", "false_alarms", "misses", "false_alarm_rate", "miss_rate")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def record_numbers(manifest):
    numbers = {}
    for row in read_rows(manifest):
        if row["label"] in LABELS:
            number = re.search(r"\bNO\s*(\d+)\s*[-–]", row["wav_member"], re.I)
            if number:
                numbers[row["record_id"]] = number[1]
    return numbers


def simulation(source, output, false_alarm_target, candidate):
    numbers = record_numbers(source / "切片清单.csv")
    folds = defaultdict(list)
    names = {BASELINE.name, candidate.name, RELEASE_CONFIGS["consistent_logistic"].name}
    for row in read_rows(output / "逐录音预测.csv"):
        if row["method"] in names and row["operating_point"] == "默认阈值":
            folds[(row["method"], row["batch"])].append(
                (numbers[row["record_id"]], row["label"], float(row["score"])))
    if not any(method == candidate.name for method, _ in folds):
        raise ValueError("结果目录不含所选候选，需使用包含该方案的留批结果")
    results = []
    for (method, batch), records in folds.items():
        for group in sorted({n for n, label, _ in records if label == LABELS[0]}, key=int):
            normal_ref = np.array([s for n, label, s in records if n == group and label == LABELS[0]])
            threshold = false_alarm_threshold(normal_ref, false_alarm_target)
            tested_normal = [s for n, label, s in records if n != group and label == LABELS[0]]
            tested_slag = [s for n, label, s in records if n != group and label == LABELS[1]]
            if not tested_normal or not tested_slag:
                continue
            false_alarms = sum(s >= threshold for s in tested_normal)
            misses = sum(s < threshold for s in tested_slag)
            results.append({
                "method": method, "batch": batch, "reference_number": group,
                "reference_count": len(normal_ref), "threshold": format(threshold, ".17g"),
                "normal_count": len(tested_normal), "slag_count": len(tested_slag),
                "false_alarms": false_alarms, "misses": misses,
                "false_alarm_rate": false_alarms / len(tested_normal), "miss_rate": misses / len(tested_slag),
            })
    write_csv(output / "现场阈值回放.csv", POINTS, results)


def export_model(output, target, config, filename):
    with np.load(output / "升级特征矩阵.npz") as data:
        x = data[config.features]
        y = data["labels"]
        b = data["batches"]
    chosen_threshold = select_threshold(held_out_scores(config, x, y, b), target)
    model = fit(config, x, y, b)
    path = output / filename
    joblib.dump({
        "model": model, "method": config.name, "features": config.features,
        "feature_version": FEATURE_VERSION, "sklearn_version": sklearn.__version__,
        "development_threshold": chosen_threshold, "false_alarm_target": target,
        "training_batches": np.unique(b).tolist(),
    }, path)
    print(json.dumps({"model_path": str(path), "training_recordings": len(y),
                      "development_threshold": chosen_threshold}, ensure_ascii=False))
    return path


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def load_model(path):
    model = joblib.load(path)
    if model["feature_version"] != FEATURE_VERSION:
        raise ValueError("模型与当前频谱特征版本不匹配")
    return model


def for_installation(model, installation):
    if "models_by_installation" not in model:
        return model
    try:
        selected = model["models_by_installation"][installation]
    except KeyError as error:
        raise ValueError("请提供模型所支持的安装编号：" +
                         "、".join(model["models_by_installation"])) from error
    return {**model, **selected}


def score_blocks(model, blocks):
    if model.get("scoring_mode") in (SPECTRAL_SEGMENTS, BATCH_STABLE, CROSS_DATE, NORMAL_SPECTRUM):
        raise ValueError("该频谱模型请通过单传感器流程评分")
    short = model.get("model_input") == SHORT_FRAME_INPUT
    feature_list = model.get("features", "spectral") if short else model["features"]
    selected = features(blocks, framewise_coarse=short)[feature_list]
    return float(score(model["model"], selected[None, :])[0])


def score_files(model, clips):
    if model.get("model_input") == SHORT_FRAME_INPUT:
        raise ValueError("短帧版需要从原始录音保留短帧，请使用 compare --raw")
    return score_blocks(model, read_clips(clips))


def calibrate(options):
    model = for_installation(load_model(options.model), options.installation)
    sources = defaultdict(list)
    boards = {}
    for row in read_rows(options.normal_manifest):
        if row["label"] != LABELS[0]:
            raise ValueError("校准清单应由实物确认正常的录音组成")
        sources[row["record_id"]].append(options.normal_manifest.parent / row["clip_path"])
        if row.get("installation_id") and row["installation_id"] != options.installation:
            raise ValueError("校准录音的安装编号不一致")
        board = row.get("board_id", "").strip()
        if boards.setdefault(row["record_id"], board) != board:
            raise ValueError("同一校准录音对应了多个板号")
    if not sources:
        raise ValueError("正常校准录音清单为空")
    values = np.array([score_files(model, clips) for clips in sources.values()])
    manual = {
        "model_sha256": fingerprint(options.model), "installation": options.installation,
        "threshold": false_alarm_threshold(values, model["false_alarm_target"]),
        "recordings": len(values), "reference_ids": list(sources), "reference_boards": sorted(set(boards.values())) if all(boards.values()) else [],
        "status": "现场试验校准",
    }
    options.output.write_text(json.dumps(manual, ensure_ascii=False, indent=2), encoding="utf-8")


def predict(options):
    model = for_installation(load_model(options.model), options.installation)
    cutoff = model["development_threshold"]
    status = "开发试判"
    if options.calibration:
        calibration = json.loads(options.calibration.read_text(encoding="utf-8"))
        if calibration["model_sha256"] != fingerprint(options.model):
            raise ValueError("校准文件对应的模型版本不同")
        if calibration["installation"] != options.installation:
            raise ValueError("校准文件与本次试判的安装编号不匹配")
        cutoff = calibration["threshold"]
        status = "现场校准试判"
    if not options.clips:
        print(json.dumps({"status": "待复核", "reason": "本条录音缺少合格稳定切割片段"}, ensure_ascii=False))
        return
    value = score_files(model, options.clips)
    print(json.dumps({"status": status, "score": value, "threshold": cutoff,
                      "prediction": LABELS[int(value >= cutoff)]}, ensure_ascii=False))

@dataclass(frozen=True)
class BlindInput:
    batch: str
    board: str
    cut: str
    installation: str
    label: str
    clips: tuple[Path, ...]


def read_blind_inputs(manifest):
    identities = {}
    paired = defaultdict(dict)
    seen_clips = set()
    for row in read_rows(manifest):
        batch, board, cut, installation, label = (
            row[k].strip() for k in ("batch", "board_id", "cut_id", "installation_id", "label")
        )
        if not all((batch, board, cut, installation)) or label not in LABELS:
            raise ValueError("每条盲测记录需要批次、板号、轨迹、安装编号和实物质检标签")
        identity = (batch, board, label)
        if identities.setdefault(cut, identity) != identity:
            raise ValueError(f"同一轨迹 {cut} 的板件、批次或质检标签不一致")
        clips = paired[cut].setdefault(installation, [])
        if row["clip_path"]:
            path = (manifest.parent / row["clip_path"]).resolve()
            if path in seen_clips:
                raise ValueError(f"同一稳定切片被重复登记：{path.name}")
            seen_clips.add(path)
            clips.append(path)
    if not paired or any(len(positions) < 2 for positions in paired.values()):
        raise ValueError("每条盲测轨迹应列出至少两个安装位置，缺可靠音频时可留空路径")
    if len({board for _, board, _ in identities.values()}) < 2:
        raise ValueError("盲测需要多块独立板件")
    return [
        BlindInput(batch, board, cut, installation, label, tuple(clips))
        for cut, (batch, board, label) in identities.items()
        for installation, clips in paired[cut].items()
    ]


def validate_blind_scope(trials, model, model_hash, calibration_paths):
    test_batches = {item.batch for item in trials}
    if test_batches.intersection(model["training_batches"]):
        raise ValueError("盲测批次已参与训练")
    test_boards = {item.board for item in trials}
    if test_boards.intersection(model.get("training_boards", [])):
        raise ValueError("盲测板件已参与训练")

    by_installation = {}
    for path in calibration_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["model_sha256"] != model_hash or not data["reference_boards"]:
            raise ValueError("盲测校准需要同版本模型及可追溯的校准板编号")
        if data["installation"] in by_installation:
            raise ValueError("同一安装编号有多个校准文件")
        if test_boards.intersection(data["reference_boards"]):
            raise ValueError("校准板与盲测板重叠")
        by_installation[data["installation"]] = data
    return by_installation


def blind_scores(trials, model, calibration):
    scores = {}
    for item in trials:
        head = for_installation(model, item.installation)
        anchor = calibration.get(item.installation)
        threshold = anchor["threshold"] if anchor else head["development_threshold"]
        value = score_files(head, item.clips) if item.clips else None
        scores[(item.cut, item.installation)] = (value, threshold, "现场校准" if anchor else "开发阈值")
    return scores


def installation_mapping(values, names):
    mapping = {}
    for value in values:
        installation, _, head = value.partition("=")
        if installation not in names or not head or installation in mapping:
            raise ValueError(f"安装编号映射无效：{value}")
        mapping[installation] = head
    return mapping


def inspect_audio(path, start, end, channel, ceiling, *, include_peak_windows=False):
    diagnostics = {"effective_start_s": start, "effective_end_s": end, "record_status": "已检查",
                   "long_valid_s": 0, "short_valid_s": 0, "short_clean_20ms": 0, "core_20ms": 0,
                   "peak_dbfs": None, "clipped_sample_fraction": None, "clean_frame_fraction": None}
    try:
        if start >= end:
            raise ValueError("同刀标注区间没有交集")
        pcm = sample_region(path, start, end, channel)
        if not pcm.size or not pcm.any():
            raise ValueError("核心区间为空或静音")
    except (OSError, EOFError, ValueError, wave.Error) as error:
        diagnostics["record_status"] = f"待复核：{error}"
        return [], [], [], diagnostics
    clipped = clipped_samples(pcm, ceiling)
    strict = [pcm[a:b].ravel() for a, b in clip_ranges(~clipped.any(axis=1))]
    fragments, short_frames = short_frame_blocks(pcm, clipped)
    total_frames = pcm.size // FRAME
    peak = max(-int(pcm.min()), int(pcm.max()))
    diagnostics.update(long_valid_s=sum(len(block) for block in strict) / SAMPLE_RATE,
                       short_valid_s=sum(len(block) for block in fragments) / SAMPLE_RATE,
                       short_clean_20ms=short_frames, core_20ms=total_frames,
                       peak_dbfs=round(20 * math.log10(peak / PCM_LIMIT), 3),
                       clipped_sample_fraction=float(clipped.mean()),
                       clean_frame_fraction=short_frames / total_frames)
    if not (strict or fragments):
        diagnostics["record_status"] = "待复核：无合格无触顶切割段"
    windows = []
    if include_peak_windows and fragments and pcm.size >= SAMPLE_RATE:
        samples = pcm.ravel()
        marked_samples = clipped.ravel()
        tail = pcm.size - SAMPLE_RATE
        starts = list(range(0, tail + 1, SAMPLE_RATE // 2))
        if starts[-1] != tail:
            starts.append(tail)
        for first in starts:
            last = first + SAMPLE_RATE
            blocks, _ = short_frame_blocks(samples[first:last], marked_samples[first:last])
            if blocks:
                windows.append(blocks)
    return strict, fragments, windows, diagnostics


def raw_audio(entry, limits, *, include_peak_windows=False):
    start, end = limits.get((entry.trial_cut(), entry.path), (entry.start, entry.end))
    return inspect_audio(entry.path, start, end, entry.channel, entry.ceiling,
                         include_peak_windows=include_peak_windows)


def raw_blocks(entry, limits):
    strict, fragments, _, diagnostics = raw_audio(entry, limits)
    return strict, fragments, diagnostics


def shared_raw_calibration(controls, target):
    return tuple({
        installation: {
            "threshold": false_alarm_threshold(np.array([values[index] for _, values in samples]), target),
            "reference_ids": [entry.id for entry, _ in samples],
            "reference_boards": sorted({entry.raw["board_id"] for entry, _ in samples}),
        } for installation, samples in controls.items()
    } for index in range(2))


def raw_comparison(options, models, hashes, target):
    entries = read_acquisition(options.manifest)
    check_pairs(entries, fixed_training_positions=False)
    by_role = defaultdict(list)
    limits = shared_recording_limits(entries)
    for entry in entries:
        by_role[entry.raw["role"]].append(entry)
    trials = [
        BlindInput(r.raw["batch"], r.raw["board_id"], r.trial_cut(), r.raw["installation_id"], r.raw["label"], ())
        for r in by_role["test"]
    ]
    if len({item.board for item in trials}) < 2:
        raise ValueError("盲测需要多块独立板件")
    names = {item.installation for item in trials}
    refs = [r for r in by_role["calibration"] if r.raw["installation_id"] in names]
    calibration_paths = (options.baseline_calibration, options.candidate_calibration)
    if refs and any(calibration_paths):
        raise ValueError("原始清单中的校准录音和已有校准文件请择一使用")
    calibration = tuple(validate_blind_scope(trials, model, digest, paths)
                        for model, digest, paths in zip(models, hashes, calibration_paths, strict=True))
    reference_boards = {r.raw["board_id"] for r in refs}
    if any(reference_boards.intersection(model.get("training_boards", [])) for model in models):
        raise ValueError("现场校准板已参与模型训练")
    mappings = (installation_mapping(options.baseline_installation, names),
                installation_mapping(options.candidate_installation, names))
    heads = tuple({name: for_installation(model, mapping.get(name, name)) for name in names}
                  for model, mapping in zip(models, mappings, strict=True))
    scores, details, controls = {}, {}, defaultdict(list)
    for entry in [*refs, *by_role["test"]]:
        installation = entry.raw["installation_id"]
        long_blocks, short_blocks, diagnostics = raw_blocks(entry, limits)
        values = []
        for by_position in heads:
            head = by_position[installation]
            blocks = short_blocks if head.get("model_input") == SHORT_FRAME_INPUT else long_blocks
            values.append(score_blocks(head, blocks) if blocks else None)
        if entry.raw["role"] == "calibration":
            if all(value is not None for value in values):
                controls[installation].append((entry, values))
        else:
            key = (entry.trial_cut(), installation)
            scores[key] = values
            details[key] = {
                **{k: entry.raw[k] for k in ("pairing_mode", "physical_cut_id", "wav_path", "channel",
                                             "stable_start_s", "stable_end_s", "clip_ceiling",
                                             *HARDWARE_FIELDS, *PROCESS_FIELDS, "gas_pressure_bar")},
                "baseline_model_installation": mappings[0].get(installation, installation),
                "candidate_model_installation": mappings[1].get(installation, installation),
                **diagnostics,
            }
    if refs:
        calibration = shared_raw_calibration(controls, target)
    results = ({}, {})
    for key, values in scores.items():
        _, installation = key
        for index, value in enumerate(values):
            anchor = calibration[index].get(installation)
            limit = anchor["threshold"] if anchor else heads[index][installation]["development_threshold"]
            results[index][key] = (value, limit, "现场校准" if anchor else "开发阈值")
    return trials, results, calibration, details


def validate_pairing(options):
    trials = read_blind_inputs(options.manifest)
    model = load_model(options.model)
    calibration = validate_blind_scope(trials, model, fingerprint(options.model), options.calibration)
    predictions = blind_scores(trials, model, calibration)
    summary = []
    groupings = defaultdict(list)
    for item in trials:
        value, cutoff, _ = predictions[(item.cut, item.installation)]
        groupings[(item.batch, item.installation)].append((item.label, value, cutoff))
    for (batch, installation), group in sorted(groupings.items()):
        good = [(value, cutoff) for label, value, cutoff in group if label == LABELS[0] and value is not None]
        bad = [(value, cutoff) for label, value, cutoff in group if label == LABELS[1] and value is not None]
        fp = sum(value >= cutoff for value, cutoff in good)
        fn = sum(value < cutoff for value, cutoff in bad)
        summary.append({
            "batch": batch, "installation_id": installation, "cut_count": len(group),
            "scored_count": len(good) + len(bad), "coverage": (len(good) + len(bad)) / len(group),
            "normal_count": sum(label == LABELS[0] for label, _, _ in group),
            "slag_count": sum(label == LABELS[1] for label, _, _ in group),
            "scored_normal": len(good), "scored_slag": len(bad), "false_alarms": fp, "missed_slag": fn,
            "false_alarm_rate": fp / len(good) if good else "",
            "miss_rate": fn / len(bad) if bad else "",
        })
    write_csv(options.output, tuple(summary[0]), summary)


def recipe_coverage(comparisons, *, single_model=False, defect_labels=LABELS[1:], scope_fields=()):
    fields = ("batch", "installation_id", *scope_fields, *HARDWARE_FIELDS, *PROCESS_FIELDS, "gas_pressure_bar")
    cohorts = defaultdict(list)
    for row in comparisons:
        cohorts[tuple(row[key] for key in fields)].append(row)
    result = []
    for key, rows in sorted(cohorts.items()):
        normal = [row for row in rows if row["label"] == LABELS[0]]
        slag = [row for row in rows if row["label"] == LABELS[1]]
        normal_scored = sum(row["eligible"] for row in normal)
        slag_scored = sum(row["eligible"] for row in slag)
        defects = [row for row in rows if row["label"] in defect_labels]
        same_process = int(bool(key[-1] and normal and defects))
        matched = sorted({row["label"] for row in defects if row["eligible"]}) if normal_scored and key[-1] else []
        comparable = int(bool(matched))
        for row in rows:
            row["recorded_process_pair_scored"] = comparable
        score_columns = ("scored_normal", "scored_slag") if single_model else ("scored_normal_by_both", "scored_slag_by_both")
        result.append({
            **dict(zip(fields, key, strict=True)),
            "normal": len(normal), "slag": len(slag),
            "normal_boards": len({row["board_id"] for row in normal}),
            "slag_boards": len({row["board_id"] for row in slag}),
            score_columns[0]: normal_scored,
            score_columns[1]: slag_scored,
            "recorded_process_both_labels": same_process,
            "recorded_process_pair_scored": comparable,
        })
        if single_model:
            result[-1]["scored_defect_labels_with_normal"] = "、".join(matched)
    return result


def compare_pairing(options):
    baseline = load_model(options.baseline)
    candidate = load_model(options.candidate)
    model_versions = {
        "baseline_method": baseline["method"], "candidate_method": candidate["method"],
        "baseline_model_sha256": fingerprint(options.baseline),
        "candidate_model_sha256": fingerprint(options.candidate),
    }
    target = options.false_alarm_target
    if target is None:
        target = candidate["false_alarm_target"]
    raw = getattr(options, "raw", False)
    if raw:
        trials, (base_scores, next_scores), (base_cal, next_cal), metadata = raw_comparison(
            options, (baseline, candidate),
            (model_versions["baseline_model_sha256"], model_versions["candidate_model_sha256"]), target
        )
    else:
        trials = read_blind_inputs(options.manifest)
        base_cal = validate_blind_scope(trials, baseline, model_versions["baseline_model_sha256"],
                                        options.baseline_calibration)
        next_cal = validate_blind_scope(trials, candidate, model_versions["candidate_model_sha256"],
                                        options.candidate_calibration)
        base_scores = blind_scores(trials, baseline, base_cal)
        next_scores = blind_scores(trials, candidate, next_cal)
        metadata = {}
    common = {}
    comparisons = []
    table = defaultdict(list)
    by_cut = defaultdict(list)
    for item in trials:
        key = (item.cut, item.installation)
        before, base_threshold, base_source = base_scores[key]
        after, next_threshold, next_source = next_scores[key]
        available = before is not None and after is not None
        common[item.cut] = common.get(item.cut, True) and available
        row = {
            "batch": item.batch, "board_id": item.board, "cut_id": item.cut,
            "installation_id": item.installation, "label": item.label,
            "eligible": int(available), "baseline_score": before, "candidate_score": after,
            "baseline_threshold": base_threshold, "candidate_threshold": next_threshold,
            "baseline_threshold_source": base_source, "candidate_threshold_source": next_source,
            "baseline_prediction": LABELS[int(before >= base_threshold)] if before is not None else "待复核",
            "candidate_prediction": LABELS[int(after >= next_threshold)] if after is not None else "待复核",
            **metadata.get(key, {}),
        }
        comparisons.append(row)
        table[(item.batch, item.installation)].append(row)
        by_cut[item.cut].append(item.installation)

    for row in comparisons:
        row["all_installations_eligible"] = int(common[row["cut_id"]])
        if raw:
            row["paired_installations"] = " / ".join(sorted(by_cut[row["cut_id"]]))
    coverage = recipe_coverage(comparisons) if raw else []

    summary = []
    for (batch, installation), records in sorted(table.items()):
        base_ref = base_cal.get(installation)
        next_ref = next_cal.get(installation)
        comparable = (base_ref is None and next_ref is None) or (
            base_ref is not None and next_ref is not None and
            base_ref["reference_ids"] and set(base_ref["reference_ids"]) == set(next_ref["reference_ids"]) and
            set(base_ref["reference_boards"]) == set(next_ref["reference_boards"])
        )
        cohorts = [
            ("本位置两版均有效", records, [row for row in records if row["eligible"]]),
            ("所有安装位置共同有效", records, [row for row in records if common[row["cut_id"]]]),
        ]
        if raw:
            matched = [row for row in records if row["recorded_process_pair_scored"]]
            cohorts.insert(0, ("全部原始录音各版可评结果", records, records))
            cohorts.append(("相同记录工艺两类均有效", matched, [row for row in matched if row["eligible"]]))
        for scope, sources, subset in cohorts:
            both = [row for row in subset if row["eligible"]]
            normal = [row for row in both if row["label"] == LABELS[0]]
            slag = [row for row in both if row["label"] == LABELS[1]]
            extra = {}
            for prefix in ("baseline", "candidate"):
                usable = [row for row in subset if row[f"{prefix}_score"] is not None]
                ng = sum(row["label"] == LABELS[0] for row in usable)
                ns = len(usable) - ng
                fp = sum(row["label"] == LABELS[0] and row[f"{prefix}_prediction"] == LABELS[1] for row in usable)
                fn = sum(row["label"] == LABELS[1] and row[f"{prefix}_prediction"] == LABELS[0] for row in usable)
                extra.update({
                    f"{prefix}_scored_normal": ng, f"{prefix}_scored_slag": ns,
                    f"{prefix}_false_alarms": fp, f"{prefix}_false_alarm_rate": fp/ng if ng else "",
                    f"{prefix}_missed_slag": fn, f"{prefix}_slag_miss_rate": fn/ns if ns else "",
                })
            fixed = sum(row["baseline_prediction"] != row["label"] == row["candidate_prediction"] for row in slag)
            regressed = sum(row["candidate_prediction"] != row["label"] == row["baseline_prediction"] for row in slag)
            summary.append({
                "batch": batch, "installation_id": installation, "scope": scope,
                **model_versions,
                "source_cuts": len(sources), "compared_cuts": len(both),
                "compared_boards": len({row["board_id"] for row in both}),
                "coverage": len(both)/len(sources) if sources else "",
                "source_normal": sum(row["label"] == LABELS[0] for row in sources),
                "source_slag": sum(row["label"] == LABELS[1] for row in sources),
                "normal_count": len(normal), "slag_count": len(slag),
                **extra,
                "slag_recovered": fixed, "slag_new_misses": regressed,
                "trial_false_alarm_target": target,
                "candidate_within_false_alarm_target": (
                    int(extra["candidate_false_alarm_rate"] <= target) if extra["candidate_scored_normal"] else ""
                ),
                "same_calibration_reference": int(bool(comparable)),
                "baseline_reference_count": len(base_ref["reference_ids"]) if base_ref else 0,
                "candidate_reference_count": len(next_ref["reference_ids"]) if next_ref else 0,
            })
    options.output.mkdir(parents=True, exist_ok=False)
    write_csv(options.output/"两版盲测对照.csv", tuple(summary[0]), summary)
    write_csv(options.output/"两版盲测逐刀.csv", tuple(comparisons[0]), comparisons)
    if raw:
        write_csv(options.output/"同工况覆盖.csv", tuple(coverage[0]), coverage)
    print(f"完成两版逐刀对照，覆盖 {len(trials)} 条轨迹与安装位置组合")


def legacy_probe(model_path, source, output):
    model = load_model(model_path)
    legacy = source / "旧高度复核"
    files = defaultdict(list)
    for row in read_rows(legacy / "旧高度切片清单.csv"):
        if row["batch"] == "1027" and row["status"] == "按人工区间导出" and row["label"] == LABELS[1]:
            files[row["wav"]].append(legacy / row["file_path"])
    rows = []
    for wav, clips in files.items():
        value = score_files(model, clips)
        rows.append({"wav": wav, "label": LABELS[1], "score": value,
                     "threshold": model["development_threshold"],
                     "decision": LABELS[int(value >= model["development_threshold"])]})
    write_csv(output / "旧批1027挂渣回放.csv", ("wav", "label", "score", "threshold", "decision"), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("export")
    train.add_argument("source", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--false-alarm-target", type=float, default=0.15)
    train.add_argument("--candidate", choices=RELEASE_CONFIGS, default="high_band_logistic")
    inspect = commands.add_parser("predict")
    inspect.add_argument("model", type=Path)
    inspect.add_argument("clips", nargs="*", type=Path)
    inspect.add_argument("--calibration", type=Path)
    inspect.add_argument("--installation")
    setup = commands.add_parser("calibrate")
    setup.add_argument("model", type=Path)
    setup.add_argument("normal_manifest", type=Path)
    setup.add_argument("output", type=Path)
    setup.add_argument("--installation", required=True)
    blind = commands.add_parser("validate")
    blind.add_argument("model", type=Path)
    blind.add_argument("manifest", type=Path)
    blind.add_argument("output", type=Path)
    blind.add_argument("--calibration", type=Path, action="append", default=[])
    compare = commands.add_parser("compare", help="用同一盲测清单直接比较两版")
    for key in ("baseline", "candidate", "manifest", "output"):
        compare.add_argument(key, type=Path)
    compare.add_argument("--baseline-calibration", type=Path, action="append", default=[])
    compare.add_argument("--candidate-calibration", type=Path, action="append", default=[])
    compare.add_argument("--raw", action="store_true", help="manifest 为原始录音采集清单")
    compare.add_argument("--baseline-installation", action="append", default=[], metavar="现场编号=模型编号")
    compare.add_argument("--candidate-installation", action="append", default=[], metavar="现场编号=模型编号")
    compare.add_argument("--false-alarm-target", type=float)
    options = parser.parse_args()
    if options.command == "export":
        if not 0 <= options.false_alarm_target < 1:
            parser.error("误报目标必须在 [0, 1) 内")
        candidate = RELEASE_CONFIGS[options.candidate]
        simulation(options.source, options.output, options.false_alarm_target, candidate)
        export_model(options.output, options.false_alarm_target, BASELINE, "原版对照模型.joblib")
        model_path = export_model(options.output, options.false_alarm_target, candidate, "泛化候选模型.joblib")
        if (options.source / "旧高度复核" / "旧高度切片清单.csv").is_file():
            legacy_probe(model_path, options.source, options.output)
    elif options.command == "predict":
        predict(options)
    elif options.command == "calibrate":
        calibrate(options)
    elif options.command == "compare":
        if options.false_alarm_target is not None and not 0 <= options.false_alarm_target < 1:
            parser.error("误报目标必须在 [0, 1) 内")
        if not options.raw and (options.baseline_installation or options.candidate_installation):
            parser.error("安装编号映射适用于 compare --raw")
        compare_pairing(options)
    else:
        validate_pairing(options)


if __name__ == "__main__":
    main()
