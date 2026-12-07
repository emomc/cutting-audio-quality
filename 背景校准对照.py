"""Replay background adjustment on matched original recordings, holding out entire dates."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import wave
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import roc_auc_score

from 切割切片 import BATCH_CEILING, SAMPLE_RATE, WINDOW, write_csv
from 泛化升级 import (CANDIDATES, LABELS, features, fit, held_out_scores, read_clips,
                       score, select_threshold)


CANDIDATE = next(c for c in CANDIDATES if c.estimator == "high_band_logistic")
FREQUENCIES = np.fft.rfftfreq(WINDOW, 1 / SAMPLE_RATE)
CENTERS = np.arange(11_000, 80_000, 2000)
TAPER = np.hanning(WINDOW)
VARIANTS = ("匹配原版", "背景谱减", "背景频响归一化")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def band_power(matrix):
    tapered = matrix.astype(np.float64) * TAPER
    energy = np.abs(np.fft.rfft(tapered, axis=1))**2
    return energy[:, 1000:8000].reshape(-1, len(CENTERS), 200).sum(axis=-1)


def reference_segment(archive, row, blocks):
    with archive.open(row["wav_member"]) as source, wave.open(source, "rb") as raw:
        if (raw.getframerate(), raw.getnchannels(), raw.getsampwidth()) != (SAMPLE_RATE, 2, 4):
            return None, "格式不符"
        first = round((float(row["label_end_s"]) + 0.75) * SAMPLE_RATE)
        available = (raw.getnframes() - first) // WINDOW
        if available < 4:
            return None, "收刀后余量不足"
        raw.setpos(first)
        audio = raw.readframes(available * WINDOW)
    tail = np.frombuffer(audio, dtype="<i4").reshape(-1, WINDOW, 2)[:, :, 0]
    clipped = ((tail <= -BATCH_CEILING) | (tail >= BATCH_CEILING)).any(axis=1)
    track = np.concatenate(blocks).reshape(-1, WINDOW)
    cut_energy = np.median(np.mean(track.astype(np.float64)**2, axis=1))
    tail_energy = np.mean(tail.astype(np.float64)**2, axis=1)
    quiet = (~clipped) & (tail_energy > 0) & (tail_energy <= cut_energy * 10**(-12/10))
    idx = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    spans = [(a, b) for a, b in zip(idx[::2], idx[1::2], strict=True) if b - a >= 4]
    if not spans:
        return None, "收刀后缺连续0.4秒低声能参考"
    a, b = max(spans, key=lambda interval: interval[1]-interval[0])
    return np.median(band_power(tail[a:b]), axis=0), ""


def corrected(blocks, background):
    noise_db = 10*np.log10(np.maximum(background, 1))
    padded = np.pad(noise_db, (2, 2), mode="edge")
    smooth = sum(padded[i:i+len(CENTERS)] for i in range(5)) / 5
    shape = np.clip(smooth - np.median(smooth), -6, 6)
    correction = 10**(-np.interp(FREQUENCIES, CENTERS, shape)/20)
    subtracted, relative = [], []
    for block in blocks:
        matrix = block.reshape(-1, WINDOW)
        energy = band_power(matrix)
        gains = np.sqrt(np.maximum(0.1, 1 - background[None, :] / np.maximum(energy, 1)))
        smooth_gain = np.stack([np.interp(FREQUENCIES, CENTERS, frame) for frame in gains])
        fft = np.fft.rfft(matrix, axis=1)
        subtracted.append(np.fft.irfft(fft * smooth_gain, n=WINDOW, axis=1).ravel())
        relative.append(np.fft.irfft(fft * correction, n=WINDOW, axis=1).ravel())
    return subtracted, relative


def replay(project, archive_path, output, target):
    tracks = defaultdict(list)
    for row in table(project / "切片清单.csv"):
        if row["label"] in LABELS:
            tracks[row["record_id"]].append(project / row["clip_path"])
    status, matrices, labels, dates = [], [], [], []
    with ZipFile(archive_path, metadata_encoding="gbk") as archive:
        for row in table(project / "原始录音质检.csv"):
            if row["record_id"] not in tracks:
                continue
            cut = list(read_clips(tracks[row["record_id"]]))
            background, reason = reference_segment(archive, row, cut)
            status.append({**{k: row[k] for k in ("record_id", "batch", "label")},
                           "reference_usable": int(background is not None), "reason": reason})
            if background is not None:
                methods = (cut, *corrected(cut, background))
                matrices.append([features(block)[CANDIDATE.features] for block in methods])
                labels.append(int(row["label"] == LABELS[1]))
                dates.append(row["batch"])
            if len(status) % 100 == 0:
                print(f"扫描 {len(status)}/{len(tracks)}，配有背景参考 {len(matrices)}", flush=True)
    if not matrices:
        raise ValueError("没有可用于背景对照的录音")
    output.mkdir(parents=True, exist_ok=True)
    fields = ("record_id", "batch", "label", "reference_usable", "reason")
    write_csv(output / "背景参考质检.csv", fields, status)
    x, y, g = np.asarray(matrices), np.asarray(labels), np.asarray(dates)
    np.savez_compressed(output/"匹配背景特征.npz", vectors=x, labels=y, batches=g)
    metrics = []
    for batch in np.unique(g):
        test = g == batch
        if len(np.unique(y[test])) != 2:
            continue
        for i, variant in enumerate(VARIANTS):
            data = x[:, i]
            inner = held_out_scores(CANDIDATE, data[~test], y[~test], g[~test])
            cutoff = select_threshold(inner, target)
            model = fit(CANDIDATE, data[~test], y[~test], g[~test])
            estimate = score(model, data[test])
            controls, defects = estimate[y[test]==0], estimate[y[test]==1]
            metrics.append({
                "batch": batch, "method": variant, "test_count": int(test.sum()),
                "normal_count": len(controls), "slag_count": len(defects),
                "full_auc": roc_auc_score(y[test], estimate),
                "partial_auc": roc_auc_score(y[test], estimate, max_fpr=target),
                "development_threshold": format(cutoff, ".17g"),
                "false_alarm_rate": np.mean(controls>=cutoff),
                "slag_miss_rate": np.mean(defects<cutoff),
            })
    if not metrics:
        raise ValueError("留批中缺同时覆盖两类的可比较组合")
    write_csv(output / "背景校准留批对照.csv", tuple(metrics[0]), metrics)
    print("参考覆盖", dict(Counter((r["batch"], r["label"], r["reference_usable"]) for r in status)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--false-alarm-target", type=float, default=0.15)
    args = parser.parse_args()
    if not 0 < args.false_alarm_target < 1:
        parser.error("误报上限须在 0 至 1 之间")
    replay(args.project, args.archive, args.output, args.false_alarm_target)
