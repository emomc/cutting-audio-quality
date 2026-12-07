"""Leave-board-out replay of the 1020 normal and insufficient-focus recordings."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from 切割切片 import SAMPLE_RATE, write_csv
from 泛化升级 import FRAME, features
from 旧高度1020预回放 import audio_anchors, machine_intervals
from 旧高度复核 import LEGACY_CEILING, read_pcm
from 短帧泛化 import short_frames


LABELS = ("正常", "焦点不足")
INSTALLATIONS = ("档名未标降高度", "档名标记降高度")
SCORED = "候选切割段"


def controller_readings(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        names = next(csv.reader(handle))
    columns = tuple(names.index(field) for field in ("TimeMs", "焦点位置", "切割气体气压"))
    return np.loadtxt(path, encoding="utf-8-sig", delimiter=",", skiprows=1, usecols=columns, ndmin=2)


def acquire(raw, guard):
    audit, usable, spectra = [], [], []
    for wav in sorted(raw.glob("*.wav")):
        board = re.search(r"\b([ABC])\b|([ABC])板", wav.name)
        if not board or not any(word in wav.name for word in ("切的好", "焦点不足", "焦点不够")):
            continue
        board_id = board[1] or board[2]
        label = LABELS[int("焦点不" in wav.name)]
        installation = INSTALLATIONS[int("降高度" in wav.name)]
        pcm = read_pcm(wav.read_bytes())
        timestamps = audio_anchors(pcm)
        log = wav.with_suffix(".csv")
        motion = machine_intervals(log)
        readings = controller_readings(log)
        for number, (start, end) in enumerate(motion, 1):
            surrounding = sorted(t for t, _ in timestamps if abs(t - end) <= 0.65)
            readings_in_cut = readings[(readings[:, 0] >= start * 1000) & (readings[:, 0] <= end * 1000)]
            focus, pressure = np.median(readings_in_cut[:, 1:], axis=0)
            row = {
                "wav": wav.name, "board": board_id, "installation": installation, "label": label,
                "label_source": "录音档名", "cut": number, "motion_start_s": start, "motion_end_s": end,
                "focus_log_median": focus, "pressure_log_median": pressure,
                "audio_anchors_s": " / ".join(f"{t:.3f}" for t in surrounding),
                "core_start_s": "", "core_end_s": "", "clean_20ms": "",
                "status": "待确认收刀时间",
            }
            audit.append(row)
            if not surrounding:
                continue
            # Use the overlap of the logged span and every plausible shifted span.
            core_start = start + max(0.0, surrounding[-1] - end) + guard
            core_end = end + min(0.0, surrounding[0] - end) - guard
            first = max(0, int(np.ceil(core_start * SAMPLE_RATE)))
            last = min(len(pcm), int(np.floor(core_end * SAMPLE_RATE)))
            last = first + (last - first) // FRAME * FRAME
            if last <= first:
                row["status"] = "重叠区间不足"
                continue
            fragments, count = short_frames(pcm[first:last, 0], LEGACY_CEILING)
            row.update(core_start_s=round(first / SAMPLE_RATE, 6), core_end_s=round(last / SAMPLE_RATE, 6),
                       clean_20ms=count, status=SCORED if fragments else "有效短帧不足")
            if fragments:
                usable.append(row)
                spectra.append(features(fragments, framewise_coarse=True)["coarse"])
    return audit, usable, np.asarray(spectra)


def fit_logistic(x, y, wav_names, train):
    labels = y[train]
    names = wav_names[train]
    counts = Counter(zip(labels, names))
    weight = np.array([1 / counts[pair] for pair in zip(labels, names, strict=True)])
    for label in (0, 1):
        selected = labels == label
        weight[selected] /= weight[selected].sum()
    weight *= len(weight) / weight.sum()
    scaler = StandardScaler().fit(x[train], sample_weight=weight)
    model = LogisticRegression(C=0.1).fit(scaler.transform(x[train]), labels, sample_weight=weight)
    return lambda values: model.decision_function(scaler.transform(values))


def class_centers(x, y, group, names, train):
    centers = []
    for height in INSTALLATIONS:
        by_label = []
        for label in (0, 1):
            eligible = train & (group == height) & (y == label)
            pieces = [x[eligible & (names == wav)].mean(axis=0) for wav in np.unique(names[eligible])]
            if not pieces:
                raise ValueError(f"{height} 的训练数据缺少 {LABELS[label]} 录音")
            by_label.append(np.mean(pieces, axis=0))
        centers.append(by_label)
    return np.asarray(centers)


def measure_board(rows, x):
    y = np.array([LABELS.index(row["label"]) for row in rows])
    boards = np.array([row["board"] for row in rows])
    installation = np.array([row["installation"] for row in rows])
    wav_names = np.array([row["wav"] for row in rows])
    focus = np.array([row["focus_log_median"] for row in rows])[:, None]
    complete_boards = [
        board for board in np.unique(boards)
        if all(set(y[(boards == board) & (installation == height)]) == {0, 1} for height in INSTALLATIONS)
    ]
    if len(complete_boards) < 2:
        raise ValueError("至少需要两块板，每块在两个工况都有可评分的正常和焦点不足录音")
    points, individual = [], []
    for board in complete_boards:
        train = (boards != board) & np.isin(boards, complete_boards)
        centers = class_centers(x, y, installation, wav_names, train)
        directions = centers[:, 1] - centers[:, 0]
        midpoints = centers.mean(axis=1)
        common_direction = directions.mean(axis=0)
        pooled = fit_logistic(x, y, wav_names, train)
        log_only = fit_logistic(focus, y, wav_names, train)
        train_boards = "+".join(b for b in complete_boards if b != board)
        for position, height in enumerate(INSTALLATIONS):
            test = (boards == board) & (installation == height)
            other = INSTALLATIONS[1 - position]
            plain = fit_logistic(x, y, wav_names, train & (installation == other))
            aligning = centers[position, 0] - centers[1 - position, 0]
            centered = x[test] - midpoints[position]
            for method, scores in (
                ("另一工况直接迁移", plain(x[test])),
                ("正常参考频谱校准", plain(x[test] - aligning)),
                ("两工况混合训练", pooled(x[test])),
                ("各工况独立方向", centered @ directions[position]),
                ("两工况共享方向并分别居中", centered @ common_direction),
                ("仅日志焦点位置", log_only(focus[test])),
            ):
                alert = scores >= 0
                actual = y[test]
                good = actual == 0
                fp = int((alert & good).sum())
                fn = int((~alert & ~good).sum())
                points.append({
                    "train_boards": train_boards, "test_board": board, "test_installation": height,
                    "method": method, "test_recordings": len(set(wav_names[test])),
                    "test_cuts": int(test.sum()), "normal": int(good.sum()), "insufficient_focus": int((~good).sum()),
                    "false_alarms": fp, "misses": fn, "auc": roc_auc_score(actual, scores),
                })
                for index, value, flagged in zip(np.flatnonzero(test), scores, alert, strict=True):
                    individual.append({
                        **rows[index], "train_boards": train_boards, "method": method,
                        "decision_score": value, "prediction": LABELS[int(flagged)],
                    })
    return points, individual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--guard-seconds", type=float, default=0.55)
    options = parser.parse_args()
    if not 0 <= options.guard_seconds < 1:
        parser.error("端点缓冲须在 0 至 1 秒之间")
    candidate_spans, rows, matrix = acquire(options.wav_directory, options.guard_seconds)
    points, cuts = measure_board(rows, matrix)
    options.output.mkdir(parents=True, exist_ok=False)
    for name, table in (
        ("切割区间复核.csv", candidate_spans),
        ("跨工况留板对照.csv", points),
        ("跨工况逐刀预测.csv", cuts),
    ):
        write_csv(options.output / name, tuple(table[0]), table)
    print(f"定位 {len(rows)}/{len(candidate_spans)} 段，留板对照 {len(points)} 项")


if __name__ == "__main__":
    main()
