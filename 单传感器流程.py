"""Train, calibrate, validate and score one recording per physical cut."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from 切割切片 import write_csv
from 切割质量模型 import (BATCH_STABLE, CROSS_DATE, NORMAL_SPECTRUM, QUALITY_LABELS,
                         high_frequency_scores, multiclass_scores, quality_margins)
from 盲测统计 import REVIEW, summarize_trials
from 泛化模型 import (BlindInput, fingerprint, for_installation, inspect_audio, load_model,
                       recipe_coverage, score_blocks, validate_blind_scope)
from 泛化升级 import LABELS, SHORT_FRAME_INPUT, false_alarm_threshold, features
from 短帧同工况训练 import SHORT_FRAME, train
from 配对数据接入 import (HARDWARE_FIELDS, PROCESS_FIELDS, capture_time, check_pairs, check_recording_spans,
                        read_acquisition, recording_spans)
from 跨日期校准 import (DAY_SCOPE, daily_profiles, day_key, index_daily_profiles, is_daily,
                       recipe_signature, resolve_threshold, validate_forward_entries)
from 频谱分段模型 import SPECTRAL_SEGMENTS, cut_spectra, segment_scores, segment_vectors
from 上机事件 import IDENTITY_FIELDS, atomic_result, audio_arguments, event_delays, phase_rejection, read_event
from 正常频谱模型 import (DEFAULT_FALSE_ALARM_TARGET, REFERENCE_COUNT, SPECTRUM_WIDTH, fine_spectrum, normal_spectrum_scores,
                         reference_profiles, train_normal_spectrum)


SEPARATE_MODELS = (SPECTRAL_SEGMENTS, BATCH_STABLE, CROSS_DATE, NORMAL_SPECTRUM)
SCORE_MODES = ("whole", "peak-1s", *SEPARATE_MODELS)


def single_entries(manifest, role):
    entries = read_acquisition(manifest, labels=QUALITY_LABELS, allow_adaptation=True)
    if any(entry.raw["pairing_mode"] != "single" for entry in entries):
        raise ValueError("请使用单传感器采集清单，每刀填写一路录音")
    check_pairs(entries)
    chosen = [entry for entry in entries if entry.raw["role"] == role]
    if not chosen:
        raise ValueError(f"清单没有 {role} 录音")
    return chosen


def score_audio(model, thresholds, installation, wav, start, end, channel, ceiling=None, *,
                calibration_mode=None, required_defects=(), acquired_at="", recipe_id="",
                signature=None, require_daily=False):
    begin = perf_counter()
    result = {"score": None, "threshold": None, "threshold_source": "", "prediction": REVIEW,
              "status": REVIEW, "reason": "", "short_valid_s": 0, "short_clean_20ms": 0, "core_20ms": 0,
              "peak_dbfs": None, "clipped_sample_fraction": None, "clean_frame_fraction": None,
              "scoring_mode": "", "scored_windows": 0, "supported_labels": [],
              "defect_scores": {}, "class_model_scores": {}, "calibration_day": "",
              "clear_below": None}
    try:
        head = for_installation(model, installation)
        model_mode = head.get("scoring_mode", "whole")
        result["supported_labels"] = list(head.get("supported_labels", LABELS))
        missing = set(required_defects).difference(result["supported_labels"])
        if missing:
            raise ValueError("此安装模型缺少要求的类别：" + "、".join(sorted(missing)))
        anchor = resolve_threshold(thresholds, installation, acquired_at, recipe_id, signature,
                                   require_daily=require_daily or model_mode == NORMAL_SPECTRUM)
        dated = anchor is not None and "day" in anchor
        if dated:
            reference_channel, reference_ceiling = anchor["recipe_signature"][-2:]
            expected_ceiling = int(reference_ceiling) if reference_ceiling else None
            if channel != int(reference_channel) or (ceiling is not None and ceiling != expected_ceiling):
                raise ValueError("评分声道或触顶参数与日期校准不一致")
            ceiling = expected_ceiling
    except ValueError as error:
        result["reason"] = str(error)
    else:
        limit = anchor["threshold"] if anchor else head["development_threshold"]
        mode = calibration_mode or (anchor.get("scoring_mode", "whole") if anchor else model_mode)
        if mode != model_mode and (mode in SEPARATE_MODELS or model_mode in SEPARATE_MODELS):
            raise ValueError("评分方式与模型不一致，请按该模型默认评分方式校准")
        short_input = head.get("model_input") == SHORT_FRAME_INPUT
        if mode != "whole" and not short_input:
            raise ValueError("分段评分需要短帧模型")
        source = "日期工艺校准" if dated else "现场校准" if anchor else "开发阈值"
        result.update(threshold=limit, threshold_source=source, scoring_mode=mode)
        if dated:
            result.update(calibration_day=anchor["day"], clear_below=anchor["clear_below"])
        regular, short, windows, details = inspect_audio(wav, start, end, channel, ceiling,
                                                         include_peak_windows=mode in ("peak-1s", SPECTRAL_SEGMENTS, BATCH_STABLE)
                                                         and "multiclass_model" not in head)
        result.update({key: details[key] for key in ("short_valid_s", "short_clean_20ms", "core_20ms",
                                                     "peak_dbfs", "clipped_sample_fraction", "clean_frame_fraction")})
        blocks = short if short_input else regular
        result["scored_windows"] = len(windows)
        defect_label = LABELS[1]
        if mode == NORMAL_SPECTRUM:
            value = None
            if short:
                shape = fine_spectrum(short)[None]
                value = float(normal_spectrum_scores(head["model"], shape, np.asarray(anchor["normal_spectrum"]))[0])
                result["scored_windows"] = 1
        elif mode == CROSS_DATE and short:
            whole = features(short, framewise_coarse=True)["spectral"]
            value = float(high_frequency_scores(head["model"], whole[None])[0])
        elif mode == BATCH_STABLE and short and "multiclass_model" in head:
            whole, _ = cut_spectra(short, windows)
            values, labels, probabilities = multiclass_scores(head["multiclass_model"], whole[None])
            value = float(values[0])
            defect_label = QUALITY_LABELS[labels[0]]
            result["class_model_scores"] = dict(zip(head["supported_labels"], map(float, probabilities[0]), strict=True))
        elif mode == BATCH_STABLE and short:
            whole, vectors = cut_spectra(short, windows)
            mask = np.ones((1, len(vectors)), dtype=bool)
            margins = quality_margins(head["defect_models"], whole[None], vectors[None], mask)
            values = {label: float(margin[0]) for label, margin in margins.items()}
            result["defect_scores"] = values
            defect_label, value = max(values.items(), key=lambda point: point[1])
        elif mode == SPECTRAL_SEGMENTS and short:
            vectors = segment_vectors(short, windows)
            mask = np.ones((1, len(vectors)), dtype=bool)
            value = float(segment_scores(head["model"], vectors[None], mask)[0])
        elif windows:
            value = max(score_blocks(head, window) for window in windows)
        else:
            value = score_blocks(head, blocks) if blocks else None
        if value is not None and math.isfinite(value):
            result["score"] = value
            if dated and value < limit and (anchor["clear_below"] is None or value >= anchor["clear_below"]):
                result["reason"] = ("日期校准缺可评分的缺陷参照" if anchor["clear_below"] is None
                                    else "评分处在正常和缺陷阈值之间")
            else:
                result.update(prediction=defect_label if value >= limit else LABELS[0],
                              status="现场校准试判" if anchor else "开发试判")
        else:
            reason = details["record_status"].removeprefix("待复核：")
            result["reason"] = reason if reason != "已检查" else "当前模型所需的有效切割片段不足"
    result["processing_ms"] = round((perf_counter() - begin) * 1000, 3)
    return result


def score_entry(model, thresholds, entry, *, calibration_mode=None):
    return score_audio(model, thresholds, entry.raw["installation_id"], entry.path,
                       entry.start, entry.end, entry.channel, entry.ceiling, calibration_mode=calibration_mode,
                       acquired_at=entry.raw.get("acquired_at", ""), recipe_id=entry.raw.get("recipe_id", ""),
                       signature=recipe_signature(entry))


def calibrate(manifest, model_path, output, *, mode=None):
    entries = single_entries(manifest, "calibration")
    model = load_model(model_path)
    if model.get("scoring_mode") == NORMAL_SPECTRUM:
        raise ValueError("正常频谱模型请用 adapt 登记当天同工况的两块正常参照板")
    mode = mode or model.get("scoring_mode", "whole")
    if set(model.get("training_boards", ())).intersection(entry.raw["board_id"] for entry in entries):
        raise ValueError("校准板已用于模型训练")
    controls = defaultdict(list)
    for entry in entries:
        result = score_entry(model, {}, entry, calibration_mode=mode)
        if result["score"] is not None:
            controls[entry.raw["installation_id"]].append((entry, result["score"]))
    if not controls:
        raise ValueError("没有可评分的独立正常校准录音")
    target = model["false_alarm_target"]
    thresholds = {
        installation: {
            "threshold": false_alarm_threshold(np.array([value for _, value in rows]), target),
            "scoring_mode": mode,
            "reference_boards": sorted({entry.raw["board_id"] for entry, _ in rows}),
            "reference_ids": [entry.id for entry, _ in rows],
            "reference_recordings": len(rows),
        }
        for installation, rows in controls.items()
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump({"model_sha256": fingerprint(model_path), "false_alarm_target": target,
                   "thresholds": thresholds}, handle, ensure_ascii=False, indent=2)
    print(f"校准使用 {sum(len(rows) for rows in controls.values())}/{len(entries)} 条正常录音，配置 {len(thresholds)} 套")


def adapt_day(manifest, model_path, output, *, false_alarm_target=None):
    entries = single_entries(manifest, "adaptation")
    model = load_model(model_path)
    if set(model.get("training_boards", ())).intersection(entry.raw["board_id"] for entry in entries):
        raise ValueError("日期校准板已用于模型训练")
    if model.get("training_days"):
        validate_forward_entries(model, entries)
    mode = model.get("scoring_mode", "whole")
    target = model["false_alarm_target"] if false_alarm_target is None else false_alarm_target
    if mode == NORMAL_SPECTRUM:
        if false_alarm_target is not None:
            raise ValueError("正常频谱模型的阈值来自早期训练，adapt 只更新当天的正常参照频谱")
        profiles = list(reference_profiles(entries).values())
    else:
        controls = defaultdict(list)
        for entry in entries:
            key, _ = day_key(entry.raw["installation_id"], entry.raw["acquired_at"], entry.raw["recipe_id"])
            result = score_entry(model, {}, entry)
            controls[key].append((entry, result["score"], result["supported_labels"]))
        profiles = daily_profiles(controls, target, mode)
    if not profiles:
        raise ValueError("没有可评分的同工况正常日期校准录音")
    used = {ident for profile in profiles for ident in profile["reference_ids"]}
    spans = recording_spans(entry for entry in entries if entry.id in used)
    if len(spans) != len(used):
        raise ValueError("有已纳入日期校准的 WAV 无法读取，未能核验校准录音的独立性")
    check_recording_spans(model.get("training_audio_spans", ()), spans)
    by_id = {span["record_id"]: span for span in spans}
    for profile in profiles:
        profile["reference_audio_spans"] = [by_id[ident] for ident in profile["reference_ids"]]
    output.parent.mkdir(parents=True, exist_ok=True)
    if not atomic_result(output, {"model_sha256": fingerprint(model_path), "false_alarm_target": target,
                                 "scope": DAY_SCOPE, "profiles": profiles}):
        raise FileExistsError(output)
    if mode == NORMAL_SPECTRUM:
        print(f"正常频谱校准生成 {len(profiles)} 套，每套使用两块独立正常参照板")
    else:
        complete = sum(record["clear_below"] is not None for record in profiles)
        print(f"日期工艺校准生成 {len(profiles)}/{len(controls)} 套，其中 {complete} 套有正常和缺陷参照")


def load_scoring(model_path, calibration_path):
    model = load_model(model_path)
    model_hash = fingerprint(model_path)
    if calibration_path is None:
        return model, {}, model_hash, ""
    content = calibration_path.read_bytes()
    frozen = json.loads(content.decode("utf-8-sig"))
    if frozen["model_sha256"] != model_hash:
        raise ValueError("校准文件与当前模型版本不一致")
    thresholds = index_daily_profiles(frozen["profiles"]) if frozen.get("scope") == DAY_SCOPE else frozen["thresholds"]
    if not thresholds or any(not cfg["reference_boards"] or not math.isfinite(cfg["threshold"])
                             or cfg.get("scoring_mode", "whole") not in SCORE_MODES
                             for cfg in thresholds.values()):
        raise ValueError("校准文件缺少有效阈值或可追溯的校准板")
    if model.get("scoring_mode") == NORMAL_SPECTRUM:
        if not is_daily(thresholds):
            raise ValueError("正常频谱模型需要当天同工况的参照频谱")
        for profile in thresholds.values():
            values = np.asarray(profile.get("normal_spectrum", ()), dtype=float)
            if (profile["scoring_mode"] != NORMAL_SPECTRUM or values.shape != (SPECTRUM_WIDTH,)
                    or not np.isfinite(values).all() or len(set(profile["reference_boards"])) != REFERENCE_COUNT
                    or profile["threshold"] != 0.0 or profile["clear_below"] != 0.0):
                raise ValueError("正常频谱校准文件参数不完整")
    return model, thresholds, model_hash, sha256(content).hexdigest()


def blind(manifest, model_path, output, calibration_path, *, accuracy_target=0.8, required_defects=(),
          forward=False, zero_miss=False):
    entries = single_entries(manifest, "test")
    model, thresholds, model_hash, calibration_hash = load_scoring(model_path, calibration_path)
    trials = [BlindInput(entry.raw["batch"], entry.raw["board_id"], entry.trial_cut(), entry.raw["installation_id"],
                         entry.raw["label"], ()) for entry in entries]
    boards = {item.board for item in trials}
    if len(boards) < 2:
        raise ValueError("盲测需要多块独立板件")
    validate_blind_scope(trials, model, model_hash, [])
    forward_checked = forward or model.get("scoring_mode") == NORMAL_SPECTRUM
    if forward_checked:
        validate_forward_entries(model, entries)
        if thresholds and not is_daily(thresholds):
            raise ValueError("前向盲测需要带日期和工艺的校准文件，请使用 adapt 生成")
    if boards.intersection(board for cfg in thresholds.values() for board in cfg["reference_boards"]):
        raise ValueError("校准板与盲测板重叠")
    if zero_miss:
        training_spans = model.get("training_audio_spans", ())
        reference_spans = [span for profile in thresholds.values() for span in profile.get("reference_audio_spans", ())]
        blind_spans = recording_spans(entries)
        check_recording_spans(training_spans, reference_spans, blind_spans)

    rows = []
    for entry in entries:
        result = score_entry(model, thresholds, entry)
        row = {
            **{key: entry.raw[key] for key in (*IDENTITY_FIELDS, "label", "wav_path", "channel",
                                               "stable_start_s", "stable_end_s", "clip_ceiling",
                                               *HARDWARE_FIELDS, *PROCESS_FIELDS, "gas_pressure_bar",
                                               "recipe_id", "acquired_at")},
            "acquisition_date": (capture_time(entry.raw["acquired_at"]).date().isoformat()
                                 if entry.raw["acquired_at"] else ""),
            "audio_scored": int(result["score"] is not None),
            "eligible": int(result["score"] is not None and result["prediction"] != REVIEW),
            "label_supported": int(entry.raw["label"] in result["supported_labels"]), **result,
        }
        rows.append(row)
    labels_for_coverage = required_defects or (LABELS[1:] if zero_miss else QUALITY_LABELS[1:])
    coverage = recipe_coverage(rows, single_model=True, defect_labels=labels_for_coverage,
                               scope_fields=("acquisition_date", "recipe_id", "channel", "clip_ceiling"))
    summary, classes = summarize_trials(rows, accuracy_target, model_hash, calibration_hash,
                                       required_defects=required_defects, zero_miss=zero_miss)
    output.mkdir(parents=True, exist_ok=False)
    for filename, table in (("盲测逐刀.csv", rows), ("盲测汇总.csv", summary),
                            ("盲测逐类.csv", classes), ("同工况覆盖.csv", coverage)):
        write_csv(output / filename, tuple(table[0]), table)
    if all(row["acquisition_date"] for row in rows):
        dated = [{**row, "batch": row["acquisition_date"]} for row in rows]
        by_date, _ = summarize_trials(dated, accuracy_target, model_hash, calibration_hash,
                                      required_defects=required_defects, zero_miss=zero_miss)
        for row in by_date:
            row["acquisition_date"] = row.pop("batch").replace("全部批次", "全部日期")
        write_csv(output / "按日期汇总.csv", tuple(by_date[0]), by_date)
    print(f"盲测 {len(rows)} 刀，自动判定 {sum(row['eligible'] for row in rows)} 刀")
    if zero_miss:
        total = next(row for row in summary
                     if row["batch"] == "全部批次" and row["scope"] == "全部录音")
        criteria = {
            "前向日期已核验": forward_checked,
            "均有当天工艺校准": bool(is_daily(thresholds) and all(
                row["acquisition_date"] and row["acquisition_date"] == row["calibration_day"] for row in rows
            )),
            "各工况均覆盖正常与目标缺陷": all(row["recorded_process_pair_scored"] for row in rows),
            "录音版本和区间已核验": bool(training_spans and len(blind_spans) == len(entries)
                                      and len(reference_spans) == sum(p["reference_recordings"] for p in thresholds.values())
                                      and reference_spans),
            "目标缺陷全部自动检出": bool(total["zero_miss_verified"]),
            "全部录音准确率达标": bool(total["correct_of_all_reaches_target"]),
        }
        verdict = "通过" if all(criteria.values()) else "未通过"
        record = {"联合验收": verdict, "核验条件": criteria, "测试刀数": total["source_cuts"],
                  "正确刀数": total["correct_cuts"], "目标缺陷未检出": total["required_defects_not_auto_detected"],
                  "正常误报": total["false_alarms"], "准确率": total["correct_of_all_cuts"], "门槛": accuracy_target,
                  "模型哈希": model_hash, "校准哈希": calibration_hash}
        atomic_result(output / "联合验收.json", record)
        print(f"联合验收{verdict}，全部录音准确率 {record['准确率']:.1%}，"
              f"目标缺陷未自动检出 {record['目标缺陷未检出']} 刀")


def watch(model_path, calibration_path, inbox, output, interval, once, *,
          require_cut_signal=False, required_defects=(), require_daily=False):
    model, thresholds, model_hash, calibration_hash = load_scoring(model_path, calibration_path)
    if not inbox.is_dir():
        raise ValueError("上机事件目录不存在")
    output.mkdir(parents=True, exist_ok=True)
    model_mode = model.get("scoring_mode")
    require_daily = require_daily or model_mode in (CROSS_DATE, NORMAL_SPECTRUM) or is_daily(thresholds)
    require_cut_signal = require_cut_signal or require_daily or model_mode == BATCH_STABLE
    flags = [require_cut_signal, sorted(set(required_defects))]
    if require_daily:
        flags.append(DAY_SCOPE)
    options = json.dumps(flags) if require_cut_signal or required_defects or require_daily else ""
    run_key = sha256((model_hash + calibration_hash + options).encode()).hexdigest()[:12]
    completed = {}
    while True:
        written = 0
        events = sorted(inbox.glob("*.ready.json"))
        known = {}
        for event in events:
            try:
                stat = event.stat()
            except FileNotFoundError:
                continue
            signature = (stat.st_mtime_ns, stat.st_size)
            if completed.get(event) == signature:
                known[event] = signature
                continue
            try:
                fields, wav = read_event(event)
            except (OSError, ValueError, TypeError, KeyError) as error:
                fields = {}
                key = sha256(event.name.encode("utf-8")).hexdigest()[:24]
                row = {"status": REVIEW, "prediction": REVIEW, "score": None, "reason": f"事件无效：{error}"}
            else:
                cut = json.dumps([fields[k] for k in IDENTITY_FIELDS[:3]], ensure_ascii=False)
                key = sha256(cut.encode("utf-8")).hexdigest()[:24]
                if (output / f"{key}-{run_key}.json").exists():
                    known[event] = signature
                    continue
                row = phase_rejection(fields, require_cut_signal)
                if row is None:
                    if require_cut_signal and not wav.is_file():
                        continue
                    row = score_audio(model, thresholds, fields["installation_id"], wav, fields["stable_start_s"],
                                      fields["stable_end_s"], fields["channel"], fields["clip_ceiling"],
                                      required_defects=required_defects, acquired_at=fields.get("acquired_at", ""),
                                      recipe_id=fields.get("recipe_id", ""), require_daily=require_daily)
            result = output / f"{key}-{run_key}.json"
            if not result.exists():
                written += atomic_result(result, {**fields, **row, **event_delays(fields), "event_file": event.name,
                                                  "model_sha256": model_hash, "calibration_sha256": calibration_hash})
            known[event] = signature
        completed = known
        if once or written:
            print(f"本轮新增 {written} 条结果", flush=True)
        if once:
            return
        sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser("train", help="根据单传感器采集清单训练")
    training.add_argument("manifest", type=Path)
    training.add_argument("output", type=Path)
    training.add_argument("--false-alarm-target", type=float)
    training.add_argument("--algorithm", choices=(SHORT_FRAME, *SEPARATE_MODELS), default=SHORT_FRAME,
                          help="支持短帧、频谱分段、综合、cross-date 和正常频谱校准 normal-spectrum")
    training.add_argument("--defect", choices=QUALITY_LABELS[1:], action="append", default=[],
                          help="batch-stable 的训练缺陷类别，可重复指定，默认挂渣")
    calibration = commands.add_parser("calibrate", help="用独立正常板生成冻结阈值")
    calibration.add_argument("--scoring", choices=SCORE_MODES,
                             help="默认沿用模型的评分方式，短帧基线可选 1 秒分段峰值 peak-1s")
    adaptation = commands.add_parser("adapt", help="用当天同工况独立板件生成日期校准")
    adaptation.add_argument("--false-alarm-target", type=float, help="单独对日期校准指定开发误报目标")
    validation = commands.add_parser("blind", help="对独立板件运行单模型盲测")
    validation.add_argument("--accuracy-target", type=float, default=0.8, help="准确率对照门槛")
    validation.add_argument("--forward", action="store_true", help="要求测试日期晚于全部训练日期")
    validation.add_argument("--zero-miss", action="store_true",
                            help="要求指定缺陷全部自动检出，默认核验挂渣")
    validation.add_argument("--required-defect", choices=QUALITY_LABELS[1:], action="append", default=[],
                            help="核查该验收类别同时有可评分样本和已训练模型，可重复指定")
    for command in (calibration, adaptation, validation):
        for field in ("model", "manifest", "output"):
            command.add_argument(field, type=Path)
    predict = commands.add_parser("predict", help="试判一个 WAV 的稳定切割区间")
    predict.add_argument("model", type=Path)
    predict.add_argument("wav", type=Path)
    predict.add_argument("--start", type=float, required=True)
    predict.add_argument("--end", type=float, required=True)
    predict.add_argument("--installation", required=True)
    predict.add_argument("--channel", type=int, default=0)
    predict.add_argument("--clip-ceiling", type=int)
    predict.add_argument("--acquired-at", default="", help="本刀带时区的采集时间，用于匹配日期校准")
    predict.add_argument("--recipe-id", default="", help="控制端工艺编号")
    polling = commands.add_parser("watch", help="跟踪已落盘的上机事件并输出逐刀 JSON")
    for field in ("model", "inbox", "output"):
        polling.add_argument(field, type=Path)
    polling.add_argument("--poll-seconds", type=float, default=0.1)
    polling.add_argument("--require-cut-signal", action="store_true", help="要求机床出光状态和对应区间")
    polling.add_argument("--require-daily-profile", action="store_true", help="要求当天同工况校准")
    polling.add_argument("--required-defect", choices=QUALITY_LABELS[1:], action="append", default=[],
                         help="要求模型覆盖该缺陷类别，可重复指定")
    polling.add_argument("--once", action="store_true")
    for command in (validation, predict, polling):
        command.add_argument("--calibration", type=Path)
    opts = parser.parse_args()
    if opts.action == "train":
        target = opts.false_alarm_target
        if target is None:
            target = DEFAULT_FALSE_ALARM_TARGET if opts.algorithm == NORMAL_SPECTRUM else 0.15
        if not 0 < target < 1:
            parser.error("误报目标须处于 0 和 1 之间")
        if opts.algorithm == NORMAL_SPECTRUM:
            if set(opts.defect).difference(LABELS[1:]):
                parser.error("正常频谱模型当前支持正常和挂渣")
            train_normal_spectrum(opts.manifest, opts.output, target)
        else:
            train(opts.manifest, opts.output, target, single_only=True, algorithm=opts.algorithm,
                  requested_defects=opts.defect)
    elif opts.action == "calibrate":
        calibrate(opts.manifest, opts.model, opts.output, mode=opts.scoring)
    elif opts.action == "adapt":
        if opts.false_alarm_target is not None and not 0 < opts.false_alarm_target < 1:
            parser.error("误报目标须处于 0 和 1 之间")
        adapt_day(opts.manifest, opts.model, opts.output, false_alarm_target=opts.false_alarm_target)
    elif opts.action == "blind":
        if not 0 < opts.accuracy_target <= 1:
            parser.error("准确率门槛须大于 0 且不超过 1")
        blind(opts.manifest, opts.model, opts.output, opts.calibration, accuracy_target=opts.accuracy_target,
              required_defects=opts.required_defect, forward=opts.forward, zero_miss=opts.zero_miss)
    elif opts.action == "predict":
        audio_arguments(opts.start, opts.end, opts.channel, opts.clip_ceiling)
        model, thresholds, *_ = load_scoring(opts.model, opts.calibration)
        print(json.dumps(score_audio(model, thresholds, opts.installation, opts.wav, opts.start, opts.end,
                                     opts.channel, opts.clip_ceiling, acquired_at=opts.acquired_at,
                                     recipe_id=opts.recipe_id), ensure_ascii=False))
    else:
        if not math.isfinite(opts.poll_seconds) or opts.poll_seconds <= 0:
            parser.error("轮询间隔须大于 0 秒")
        watch(opts.model, opts.calibration, opts.inbox, opts.output, opts.poll_seconds, opts.once,
              require_cut_signal=opts.require_cut_signal, required_defects=opts.required_defect,
              require_daily=opts.require_daily_profile)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已停止旁路")
