"""Replay cut quality detection using the surviving 20 ms acoustic frames."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.metrics import roc_auc_score

from 切割切片 import BATCH_CEILING, PCM_LIMIT, WINDOW, clip_ranges, write_csv
from 同刀一致性训练 import V3, proxy_data
from 泛化模型 import for_installation, score_blocks
from 泛化升级 import (FEATURE_VERSION, FRAME, LABELS, SHORT_FRAME_INPUT, features, fit, score,
                       select_threshold, short_frame_blocks)
from 通道校准 import core_pcm, read_quality
from 配对数据接入 import clipped_samples, sample_region


BASELINE = "分位置频谱"
CANDIDATE = "20毫秒短帧频谱"
CHANNEL = 1
MODEL_INPUT = SHORT_FRAME_INPUT


def short_frames(pcm, ceiling):
    return short_frame_blocks(pcm, (pcm <= -ceiling) | (pcm >= ceiling))


def records(archive_path, quality_path):
    rows = read_quality(quality_path)
    strict, short, counts = [], [], []
    with ZipFile(archive_path, metadata_encoding="gbk") as archive:
        for row in rows:
            region = core_pcm(archive, row)[:, :, CHANNEL]
            valid = ((region > -BATCH_CEILING) & (region < BATCH_CEILING)).all(axis=1)
            long_blocks = [region[a:b].ravel() for a, b in clip_ranges(valid)]
            short_blocks, count = short_frames(region, BATCH_CEILING)
            strict.append(features(long_blocks)[V3.features] if long_blocks else None)
            short.append(features(short_blocks, framewise_coarse=True)[V3.features] if short_blocks else None)
            counts.append(count)
    return rows, strict, short, np.asarray(counts)


def fit_threshold(x, y, dates, training, target):
    if len(np.unique(dates[training])) < 2:
        raise ValueError("开发校准需要至少两个训练批次")
    controls = {}
    for date in np.unique(dates[training]):
        hold = training & (dates == date)
        keep = training & ~hold
        if len(np.unique(y[keep])) != 2 or not np.any(y[hold] == 0):
            raise ValueError(f"{date} 的留批训练或校准类别不足")
        model = fit(V3, x[keep], y[keep], dates[keep])
        controls[date] = (y[hold], score(model, x[hold]))
    return fit(V3, x[training], y[training], dates[training]), select_threshold(controls, target)


def summarize(method, date, population, y, scores, cutoff, target):
    normal, slag = y == 0, y == 1
    scored = np.isfinite(scores)
    alerts = scores >= cutoff
    ng, ns = int((normal & scored).sum()), int((slag & scored).sum())
    false = int((normal & alerts).sum())
    found = int((slag & alerts).sum())
    source_ng, source_ns = int(normal.sum()), int(slag.sum())
    return {
        "method": method, "batch": date, "population": population, "threshold": cutoff,
        "source_cuts": len(y), "source_normal": source_ng, "source_slag": source_ns,
        "scored_normal": ng, "scored_slag": ns, "coverage": (ng + ns) / len(y),
        "normal_for_review": source_ng - ng, "slag_for_review": source_ns - ns,
        "false_alarms": false, "detected_slag": found, "missed_slag_among_scored": ns - found,
        "false_alarm_rate_among_scored": false / ng if ng else "",
        "slag_miss_rate_among_scored": (ns - found) / ns if ns else "",
        "slag_detection_of_source": found / source_ns if source_ns else "",
        "auc_among_scored": roc_auc_score(y[scored], scores[scored]) if ng and ns else "",
        "partial_auc_among_scored": roc_auc_score(y[scored], scores[scored], max_fpr=target) if ng and ns else "",
        "false_alarm_target": target,
    }


def vector_matrix(values, width):
    return np.asarray([np.full(width, np.nan) if vector is None else vector for vector in values])


def replay(project, archive_path, output, target):
    quality = project / "原始录音质检.csv"
    paired = proxy_data(project / "泛化稳定性结果/同刀通道回放/同刀特征.npz",
                        project / "泛化高频分支结果/升级特征矩阵.npz", quality)
    rows, strict, short, counts = records(archive_path, quality)
    y = np.array([LABELS.index(row["label"]) for row in rows])
    dates = np.array([row["batch"] for row in rows])
    wide = paired.x.shape[-1]
    strict, short = vector_matrix(strict, wide), vector_matrix(short, wide)
    old_ok, new_ok = np.isfinite(strict).all(axis=1), np.isfinite(short).all(axis=1)
    points, details = [], []
    for date in np.unique(dates):
        testing = dates == date
        original, t0 = fit_threshold(
            paired.x[:, CHANNEL], paired.y, paired.batches, paired.batches != date, target
        )
        updated, t1 = fit_threshold(short, y, dates, new_ok & ~testing, target)
        old_scores, new_scores = np.full(len(y), np.nan), np.full(len(y), np.nan)
        if np.any(testing & old_ok):
            old_scores[testing & old_ok] = score(original, strict[testing & old_ok])
        if np.any(testing & new_ok):
            new_scores[testing & new_ok] = score(updated, short[testing & new_ok])
        for name, values, cutoff in ((BASELINE, old_scores, t0), (CANDIDATE, new_scores, t1)):
            for cohort, selected in (
                ("全部原始录音", testing),
                ("两版均有效", testing & old_ok & new_ok),
                ("短帧新增可用", testing & new_ok & ~old_ok),
                ("原版单独可用", testing & old_ok & ~new_ok),
            ):
                if np.any(selected):
                    points.append(summarize(name, date, cohort, y[selected], values[selected], cutoff, target))
        for index in np.flatnonzero(testing):
            row = rows[index]
            details.append({
                "batch": date, "record_id": row["record_id"], "wav_member": row["wav_member"],
                "label": row["label"], "clean_20ms_frames": counts[index],
                "core_20ms_frames": int(row["core_windows"]) * WINDOW // FRAME,
                "baseline_score": old_scores[index] if old_ok[index] else "",
                "short_frame_score": new_scores[index] if new_ok[index] else "",
                "baseline_prediction": LABELS[int(old_scores[index] >= t0)] if old_ok[index] else "待复核",
                "short_frame_prediction": LABELS[int(new_scores[index] >= t1)] if new_ok[index] else "待复核",
            })
    model, threshold = fit_threshold(short, y, dates, new_ok, target)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "留批对照.csv", tuple(points[0]), points)
    write_csv(output / "留批逐刀结果.csv", tuple(details[0]), details)
    joblib.dump({
        "model": model, "method": CANDIDATE, "model_input": MODEL_INPUT, "feature_version": FEATURE_VERSION,
        "sklearn_version": sklearn_version, "clip_ceiling": BATCH_CEILING, "source_channel": CHANNEL,
        "development_threshold": threshold, "false_alarm_target": target,
        "training_batches": np.unique(dates[new_ok]).tolist(), "training_cuts": int(new_ok.sum()),
        "data_scope": "20 kW空气切割16 mm碳钢的历史第二声道",
    }, output / "短帧候选模型.joblib")
    print(f"覆盖原始录音 {len(y)} 条，原版有效 {old_ok.sum()} 条，短帧有效 {new_ok.sum()} 条")


def duplex_models(x, y, dates, selected, method):
    available = selected[:, None] & np.isfinite(x).all(axis=-1)
    if method == "分声道短帧":
        return tuple(fit(V3, x[available[:, i], i], y[available[:, i]], dates[available[:, i]])
                     for i in range(2))
    cuts, views = np.nonzero(available)
    indices = np.full(available.shape, -1)
    indices[cuts, views] = np.arange(len(cuts))
    pairs = indices[available.all(axis=1)]
    strength = 1.0 if method == "短帧同刀一致性" else 0.0
    model = fit(V3, x[cuts, views], y[cuts], dates[cuts], pairs=pairs, strength=strength)
    return model, model


def duplex_replay(project, archive_path, output, target):
    rows = read_quality(project / "原始录音质检.csv")
    per_view = ([], [])
    with ZipFile(archive_path, metadata_encoding="gbk") as archive:
        for row in rows:
            pcm = core_pcm(archive, row)
            for channel in range(2):
                blocks, _ = short_frames(pcm[:, :, channel], BATCH_CEILING)
                per_view[channel].append(features(blocks, framewise_coarse=True)[V3.features] if blocks else None)
    width = len(next(x for view in per_view for x in view if x is not None))
    x = np.stack([vector_matrix(view, width) for view in per_view], axis=1)
    y = np.array([LABELS.index(row["label"]) for row in rows])
    dates = np.array([row["batch"] for row in rows])
    available = np.isfinite(x).all(axis=-1)
    points = []
    for held in np.unique(dates):
        test = dates == held
        for method in ("分声道短帧", "两声道混训短帧", "短帧同刀一致性"):
            models = duplex_models(x, y, dates, ~test, method)
            calibration = ({}, {})
            for other in np.unique(dates[~test]):
                fold = duplex_models(x, y, dates, ~test & (dates != other), method)
                for i in range(2):
                    control = (dates == other) & available[:, i]
                    calibration[i][other] = (y[control], score(fold[i], x[control, i]))
            for i in range(2):
                tested = test & available[:, i]
                scores = np.full(len(rows), np.nan)
                scores[tested] = score(models[i], x[tested, i])
                point = summarize(method, held, "历史双声道回放", y[test], scores[test],
                                  select_threshold(calibration[i], target), target)
                points.append({"channel": i, **point})
    write_csv(output, tuple(points[0]), points)
    print(f"写出 {len(points)} 项留批结果，有效录音数 {available.sum(axis=0).tolist()}")


def predict(options):
    bundle = joblib.load(options.model)
    if bundle.get("model_input") != MODEL_INPUT or bundle.get("feature_version") != FEATURE_VERSION:
        raise ValueError("模型与短帧特征版本不匹配")
    model = for_installation(bundle, options.installation)
    ceiling = options.clip_ceiling if options.clip_ceiling is not None else bundle.get("clip_ceiling")
    channel = options.channel if options.channel is not None else bundle.get("source_channel")
    if channel is None:
        raise ValueError("请用 --channel 指定原始 WAV 的声道，从 0 开始")
    region = sample_region(options.wav, options.start, options.end, channel)
    if "source_channel" in bundle:
        blocks, count = short_frames(region, ceiling)
    else:
        clipped = clipped_samples(region, ceiling) if region.size else np.empty(region.shape, dtype=bool)
        blocks, count = short_frame_blocks(region, clipped)
    result = {"clean_20ms_frames": count, "core_20ms_frames": region.size // FRAME}
    if blocks:
        value = score_blocks(model, blocks)
        cutoff = model["development_threshold"]
        result.update(status="开发试判", prediction=LABELS[int(value >= cutoff)], score=value, threshold=cutoff)
    else:
        result.update(status="待复核", reason="未触顶的有效切割帧不足")
    print(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay_command = commands.add_parser("replay", help="在历史双声道录音上整批留出验证并导出候选模型")
    duplex = commands.add_parser("duplex-replay", help="比较两路分别训练和合用两路训练的短帧模型")
    for command in (replay_command, duplex):
        for field in ("project", "archive", "output"):
            command.add_argument(field, type=Path)
        command.add_argument("--false-alarm-target", type=float, default=0.15)
    trial = commands.add_parser("predict", help="对人工标注了切割区间的原始录音试判")
    trial.add_argument("model", type=Path)
    trial.add_argument("wav", type=Path)
    trial.add_argument("--start", type=float, required=True, help="人工标注的切割起点，秒")
    trial.add_argument("--end", type=float, required=True, help="人工标注的切割终点，秒")
    trial.add_argument("--channel", type=int, help="从0开始的录音声道，默认使用开发声道")
    trial.add_argument("--installation", help="使用分安装模型时的安装编号")
    trial.add_argument("--clip-ceiling", type=int, help="采集链实测的触顶绝对样本值")
    args = parser.parse_args()
    if args.command in ("replay", "duplex-replay"):
        if not 0 < args.false_alarm_target < 1:
            parser.error("误报目标须处于 0 和 1 之间")
        runner = replay if args.command == "replay" else duplex_replay
        runner(args.project, args.archive, args.output, args.false_alarm_target)
    else:
        if args.clip_ceiling is not None and not 0 < args.clip_ceiling < PCM_LIMIT:
            parser.error("触顶值须介于 0 和 32 位 PCM 的正上限之间")
        predict(args)


if __name__ == "__main__":
    main()
