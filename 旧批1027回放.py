"""Compare frozen models on legacy cutting audio and locate cases for review."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
import re

import numpy as np

from 切割切片 import SAMPLE_RATE, WINDOW, clip_ranges, write_csv
from 泛化模型 import for_installation, load_model, read_rows
from 泛化升级 import LABELS, false_alarm_threshold, features, score
from 旧高度复核 import LEGACY_CEILING, acoustic_core, motion_interval, read_pcm
from 短帧泛化 import MODEL_INPUT, short_frames
from 配对数据接入 import sample_region


CHANNEL = 1
MANUAL = "人工标注"
CANDIDATE = "文件名与自动定位，待确认"
CONFLICT = "人工区间需核对"
NO_INTERVAL = "无可靠区间"
REVIEW = "待复核"


def proposed_cut(path):
    log = path.with_suffix(".csv")
    if not log.is_file():
        return None, None, "缺少机床日志"
    motion = motion_interval(log.read_bytes())
    if motion is None:
        return None, None, "缺少可靠的机床运动区间"
    pcm = read_pcm(path.read_bytes())
    phase, reason = acoustic_core(pcm, motion)
    return phase, pcm, reason


def detect(model, blocks, *, framewise=False):
    if not blocks:
        return None
    x = features(blocks, framewise_coarse=framewise)[model.get("features", "spectral")]
    return float(score(model["model"], x[None, :])[0])


def decisions(value, threshold):
    return LABELS[int(value >= threshold)] if value is not None and threshold is not None else REVIEW


def inspect_cut(row, path, models):
    wav = row["wav"]
    group = re.search(r"\bno\s*(\d+)", wav, re.I)
    if group is None:
        raise ValueError(f"无法核对 {wav} 的文件名分组")
    phase, pcm, reason = proposed_cut(path)
    candidate_start, candidate_end, clock_shift, acoustic_drop = phase if phase else (None,) * 4
    record = {
        "wav": wav, "filename_group": f"NO{group[1]}", "label": row["label"],
        "label_source": "文件名", "status": NO_INTERVAL,
        "annotation_start_s": row["annotation_start_s"], "annotation_end_s": row["annotation_end_s"],
        "candidate_start_s": candidate_start, "candidate_end_s": candidate_end,
        "clock_shift_s": clock_shift, "acoustic_drop_db": acoustic_drop,
        "automatic_candidate_inside_annotation": "",
        "short_valid_20ms_frames": "", "baseline_score": None, "short_frame_score": None,
        "reason": reason,
    }
    if row["status"] == "按人工区间导出":
        start, end = float(row["annotation_start_s"]), float(row["annotation_end_s"])
        region = sample_region(path, start, end, CHANNEL)
        record.update(status=MANUAL, label_source="人工标注", reason="")
        if phase is not None:
            record["automatic_candidate_inside_annotation"] = int(start <= candidate_start < candidate_end <= end)
    elif row["annotation_start_s"]:
        record.update(status=CONFLICT, reason=row["reason"])
        return record
    elif phase is not None:
        first = math.ceil(candidate_start * SAMPLE_RATE)
        last = math.floor(candidate_end * SAMPLE_RATE)
        samples = (last - first) // WINDOW * WINDOW
        region = pcm[first:first + samples, CHANNEL].reshape(-1, WINDOW)
        record.update(status=CANDIDATE, reason="机床运动与收刀声交叉定位")
    else:
        return record
    clean = ((region > -LEGACY_CEILING) & (region < LEGACY_CEILING)).all(axis=1)
    regular = [region[a:b].ravel() for a, b in clip_ranges(clean)]
    fragments, n = short_frames(region, LEGACY_CEILING)
    record.update(baseline_score=detect(models[0], regular),
                  short_frame_score=detect(models[1], fragments, framewise=True),
                  short_valid_20ms_frames=n)
    return record


def reference_thresholds(rows, key, target):
    by_group = defaultdict(list)
    for row in rows:
        if row["status"] == CANDIDATE and row["label"] == LABELS[0] and row[key] is not None:
            by_group[row["filename_group"]].append(row[key])
    group_limits = {group: false_alarm_threshold(np.asarray(values), target) for group, values in by_group.items()}
    thresholds = {}
    for group in {row["filename_group"] for row in rows}:
        controls = [other for other in group_limits if other != group]
        if controls:
            thresholds[group] = (max(group_limits[other] for other in controls),
                                 sum(len(by_group[other]) for other in controls))
    return thresholds


def summarize(rows, model_fields):
    summary = []
    cohorts = defaultdict(list)
    for row in rows:
        if row["status"] in (MANUAL, CANDIDATE):
            for group in ("全部", row["filename_group"]):
                cohorts[(group, row["status"], row["label"])].append(row)
    for (group, source, label), items in sorted(cohorts.items()):
        for name, pred in model_fields:
            normal = sum(r[pred] == LABELS[0] for r in items)
            slag = sum(r[pred] == LABELS[1] for r in items)
            summary.append({
                "filename_group": group, "scope": source, "label": label, "method": name,
                "source_recordings": len(items), "scored": normal + slag,
                "normal_predictions": normal, "slag_alerts": slag, "needs_review": len(items) - normal - slag,
                "alert_rate_among_scored": slag / (normal + slag) if normal + slag else "",
            })
    return summary


def replay(raw, manifest, baseline, short_model, output):
    original = for_installation(load_model(baseline), f"ch{CHANNEL}")
    short = load_model(short_model)
    if short.get("model_input") != MODEL_INPUT or short.get("source_channel") != CHANNEL:
        raise ValueError("短帧版需要与本回放声道匹配")
    if any("1027" in model["training_batches"] for model in (original, short)):
        raise ValueError("1027 已用于拟合，无法作为独立迁移回放")
    inputs = [row for row in read_rows(manifest) if row["batch"] == "1027" and row["label"] in LABELS]
    if not inputs or len({row["wav"] for row in inputs}) != len(inputs):
        raise ValueError("1027 清单需要有效且唯一的录音")
    records = [inspect_cut(row, raw / row["wav"], (original, short)) for row in inputs]
    fields = []
    for model, prefix in ((original, "baseline"), (short, "short_frame")):
        key = prefix + "_score"
        fixed = model["development_threshold"]
        by_group = reference_thresholds(records, key, short["false_alarm_target"])
        fields.extend(((f'{model["method"]}，开发阈值', prefix + "_prediction"),
                       (f'{model["method"]}，正常候选校准', prefix + "_calibrated_prediction")))
        for row in records:
            calibrated, count = by_group.get(row["filename_group"], (None, 0))
            row.update({
                prefix + "_threshold": fixed,
                prefix + "_prediction": decisions(row[key], fixed),
                prefix + "_reference_threshold": calibrated,
                prefix + "_reference_count": count,
                prefix + "_calibrated_prediction": decisions(row[key], calibrated),
            })
    table = summarize(records, fields)
    if not table:
        raise ValueError("没有可回放的旧批录音")
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "1027逐录音回放.csv", tuple(records[0]), records)
    write_csv(output / "1027回放汇总.csv", tuple(table[0]), table)
    pending = [row for row in records if row["status"] in (CANDIDATE, CONFLICT)]
    review_fields = ("wav", "filename_group", "label", "status", "annotation_start_s", "annotation_end_s",
                     "candidate_start_s", "candidate_end_s", "reason")
    write_csv(output / "1027切割区间待确认.csv", review_fields,
              [{key: row[key] for key in review_fields} for row in pending])
    print(f"回放 {len(records)} 条录音，整理 {len(pending)} 条待确认区间")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("wav_directory", "review_manifest", "baseline_model", "short_model", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    replay(args.wav_directory, args.review_manifest, args.baseline_model, args.short_model, args.output)
