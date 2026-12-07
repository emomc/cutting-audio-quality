"""Use two verified normal cuts to align the 60–80 kHz spectrum for one recipe."""

from collections import Counter, defaultdict

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from 切割切片 import SAMPLE_RATE, write_csv
from 切割质量模型 import NORMAL_SPECTRUM, QUALITY_LABELS
from 泛化升级 import FEATURE_VERSION, FRAME, LABELS, SHORT_FRAME_INPUT, false_alarm_threshold
from 泛化模型 import inspect_audio
from 跨日期校准 import day_key, recipe_signature, training_clock
from 配对数据接入 import capture_time, check_pairs, check_recording_spans, read_acquisition, recording_spans


DEFAULT_FALSE_ALARM_TARGET = 0.35
REFERENCE_COUNT = 2
ALIGNMENT = 0.5
# The replay-selected allowance is measured in held-group normal-score IQRs.
MARGIN_ALLOWANCE = 0.08
FOLDS = 3
TAPER = np.hanning(FRAME)
BIN_EDGES = np.arange(0, FRAME // 2 + 1, 4)
HIGH = slice(60_000 * FRAME // (4 * SAMPLE_RATE), 80_000 * FRAME // (4 * SAMPLE_RATE))
SPECTRUM_WIDTH = HIGH.stop - HIGH.start


def fine_spectrum(blocks):
    frames = np.concatenate([block.reshape(-1, FRAME) for block in blocks]).astype(np.float64)
    frames /= 2**31
    frames -= frames.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(frames * TAPER, axis=1))**2
    accumulated = np.pad(power.cumsum(axis=1), ((0, 0), (1, 0)))
    intervals = accumulated[:, BIN_EDGES[1:]] - accumulated[:, BIN_EDGES[:-1]]
    median = np.median(10 * np.log10(np.maximum(intervals, 1.e-20)), axis=0)
    return (median - np.median(median))[HIGH]


def fit_normal_spectrum(spectra, references, labels, groups, boards, target, *,
                        margin=MARGIN_ALLOWANCE, reference_boards=None):
    values = spectra - ALIGNMENT * references
    if len(np.unique(groups)) < FOLDS:
        raise ValueError("正常频谱模型至少需要 3 组有独立正常参照的训练工况")
    ensemble = []
    folds = GroupKFold(n_splits=FOLDS).split(values, labels, groups)
    for train, validation in folds:
        train = train[~np.isin(boards[train], boards[validation])]
        if reference_boards is not None:
            held = set().union(*(reference_boards[group] for group in np.unique(groups[validation])))
            shared = [group for group in np.unique(groups[train]) if held.intersection(reference_boards[group])]
            train = train[~np.isin(groups[train], shared)]
        if len(set(labels[train])) != len(LABELS) or not np.any(labels[validation] == 0):
            raise ValueError("按工况和板件隔离后，训练或阈值验证样本不足")
        rows = list(zip(groups[train], labels[train], strict=True))
        counts = Counter(rows)
        weights = np.array([1 / counts[row] for row in rows])
        weights *= len(weights) / weights.sum()
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.025, max_iter=600))
        model.fit(values[train], labels[train], logisticregression__sample_weight=weights)
        normal = model.decision_function(values[validation[labels[validation] == 0]])
        q25, q75 = np.quantile(normal, (0.25, 0.75))
        scale = float(max(q75 - q25, 1.e-6))
        threshold = false_alarm_threshold(normal, target) - margin * scale
        ensemble.append((model, threshold, scale))
    return ensemble


def normal_spectrum_scores(ensemble, spectra, references):
    values = spectra - ALIGNMENT * references
    margins = [(model.decision_function(values) - threshold) / scale
               for model, threshold, scale in ensemble]
    return np.median(margins, axis=0)


def read_spectrum(entry):
    _, short, _, details = inspect_audio(entry.path, entry.start, entry.end, entry.channel, entry.ceiling)
    return (fine_spectrum(short) if short else None), details


def reference_profiles(entries):
    groups = defaultdict(list)
    for entry in entries:
        key, stamp = day_key(entry.raw["installation_id"], entry.raw["acquired_at"], entry.raw["recipe_id"])
        groups[key].append((stamp, entry))

    profiles = {}
    for key, rows in sorted(groups.items()):
        date, installation, recipe = key
        signatures = {tuple(recipe_signature(entry)) for _, entry in rows}
        if len(signatures) != 1 or not all(entry.raw["gas_pressure_bar"] for _, entry in rows):
            raise ValueError(f"{date} 的工艺 {recipe} 需要一致的安装、工艺、声道和采集参数")
        chosen, spectra, board_ids = [], [], set()
        for stamp, entry in sorted(rows, key=lambda pair: (pair[0], pair[1].id)):
            board = entry.raw["board_id"]
            if entry.raw["label"] != LABELS[0] or board in board_ids:
                continue
            spectrum, _ = read_spectrum(entry)
            if spectrum is None:
                continue
            chosen.append((stamp, entry))
            spectra.append(spectrum)
            board_ids.add(board)
            if len(chosen) == REFERENCE_COUNT:
                break
        if len(chosen) != REFERENCE_COUNT:
            raise ValueError(f"{date} 的工艺 {recipe} 缺少 2 块独立、实物确认正常且声音有效的参照板")
        profiles[key] = {
            "day": date, "installation_id": installation, "recipe_id": recipe,
            "threshold": 0.0, "clear_below": 0.0, "scoring_mode": NORMAL_SPECTRUM,
            "reference_boards": sorted(board_ids),
            "reference_ids": [entry.id for _, entry in chosen],
            "reference_recordings": REFERENCE_COUNT,
            "reference_count_by_label": {LABELS[0]: REFERENCE_COUNT},
            "last_reference_at": chosen[-1][0].isoformat(),
            "recipe_signature": list(next(iter(signatures))),
            "normal_spectrum": np.mean(spectra, axis=0).tolist(),
        }
    return profiles


def train_normal_spectrum(manifest, output, target):
    entries = read_acquisition(manifest, labels=QUALITY_LABELS, allow_adaptation=True)
    if any(entry.raw["pairing_mode"] != "single" for entry in entries):
        raise ValueError("正常频谱模型需要单传感器清单")
    check_pairs(entries)
    controls = [entry for entry in entries if entry.raw["role"] == "calibration"]
    profiles = reference_profiles(controls)
    if not profiles:
        raise ValueError("训练清单需要在 calibration 行登记各工况的独立正常参照")
    group_numbers = {key: index for index, key in enumerate(profiles)}

    cut_rows, quality = [], []
    for entry in entries:
        if entry.raw["role"] != "train" or entry.raw["label"] not in LABELS:
            continue
        key, stamp = day_key(entry.raw["installation_id"], entry.raw["acquired_at"], entry.raw["recipe_id"])
        profile = profiles.get(key)
        spectrum = None
        if profile is None:
            status = "待复核：没有同日期、同安装、同工艺的正常参照"
        elif recipe_signature(entry) != profile["recipe_signature"]:
            status = "待复核：切割参数和正常参照不一致"
        elif stamp <= capture_time(profile["last_reference_at"]):
            status = "待复核：训练样本采集时间必须晚于正常参照"
        else:
            spectrum, details = read_spectrum(entry)
            status = details["record_status"]
            if spectrum is None and status == "已检查":
                status = "待复核：缺少有效的 20 ms 切割短帧"
        if spectrum is not None:
            cut_rows.append((entry, key, spectrum))
        quality.append({key: entry.raw[key] for key in (
            "board_id", "cut_id", "batch", "label", "wav_path", "acquired_at", "installation_id", "recipe_id"
        )} | {"status": status, "usable": int(spectrum is not None)})

    classes = defaultdict(set)
    for entry, key, _ in cut_rows:
        classes[key].add(entry.raw["label"])
    matched = {key for key, labels in classes.items() if labels == set(LABELS)}
    selected = [(entry, key, spectrum) for entry, key, spectrum in cut_rows if key in matched]
    if len(matched) < FOLDS:
        raise ValueError("训练需要至少 3 组同工况且含正常与挂渣的有效录音，每组配 2 块独立正常参照板")
    recordings, keys, spectra = zip(*selected, strict=True)
    ensemble = fit_normal_spectrum(
        np.stack(spectra), np.array([profiles[key]["normal_spectrum"] for key in keys]),
        np.array([LABELS.index(entry.raw["label"]) for entry in recordings]),
        np.array([group_numbers[key] for key in keys]),
        np.array([entry.raw["board_id"] for entry in recordings]), target,
        reference_boards={group_numbers[key]: profiles[key]["reference_boards"] for key in matched},
    )
    reference_ids = {ident for key in matched for ident in profiles[key]["reference_ids"]}
    fitted = [*recordings, *(entry for entry in controls if entry.id in reference_ids)]
    spans = recording_spans(fitted)
    if len(spans) != len(fitted):
        raise ValueError("有已纳入训练的 WAV 无法读取，未能核验训练录音的独立性")
    check_recording_spans(spans)
    metadata = {
        "feature_version": FEATURE_VERSION, "model_input": SHORT_FRAME_INPUT,
        "scoring_mode": NORMAL_SPECTRUM, "method": "正常频谱校准", "model": ensemble,
        "supported_labels": LABELS, "development_threshold": 0.0, "false_alarm_target": target,
        "training_boards": sorted({entry.raw["board_id"] for entry in fitted}),
        "training_batches": sorted({entry.raw["batch"] for entry in fitted}),
        "training_audio_spans": spans,
        **training_clock(fitted),
    }
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump(metadata, output / "正常频谱校准.joblib")
    write_csv(output / "训练频谱质检.csv", tuple(quality[0]), quality)
    print(f"正常频谱模型使用 {len(recordings)} 刀，纳入 {len(matched)} 组同工况样本")
