"""Evaluate spectral calibration on clean, simultaneous channels from the same cut."""

import argparse
import csv
from pathlib import Path
import wave
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import roc_auc_score

from 切割切片 import BATCH_CEILING, SAMPLE_RATE, WINDOW, clip_ranges, write_csv
from 泛化升级 import CANDIDATES, LABELS, features, fit, score


EDGES = np.arange(10_000, 80_001, 2_000)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
CANDIDATE = next(config for config in CANDIDATES if config.estimator == "consistent_logistic")
METRICS = ("batch", "method", "train_reference_recordings", "paired_count", "normal_count",
           "slag_count", "auc", "partial_auc_at_15pct", "false_alarms_at_half", "misses_at_half")
COVERAGE = ("batch", "label", "raw_recordings", "paired_usable", "coverage")
DETAILS = ("batch", "label", "record_id", "channel0", "channel1", "channel1_corrected")


def read_quality(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["label"] in LABELS and row["core_windows"]]


def core_pcm(archive, row):
    with archive.open(row["wav_member"]) as source, wave.open(source, "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (SAMPLE_RATE, 2, 4):
            raise ValueError(f'{row["wav_member"]} 的原始格式需要双声道192 kHz 32位PCM')
        audio.setpos(round(float(row["core_start_s"]) * SAMPLE_RATE))
        count = int(row["core_windows"])
        return np.frombuffer(audio.readframes(count * WINDOW), dtype="<i4").reshape(count, WINDOW, 2)


def paired_blocks(archive, row):
    pcm = core_pcm(archive, row)
    usable = ~((pcm <= -BATCH_CEILING) | (pcm >= BATCH_CEILING)).any(axis=(1, 2))
    return [pcm[a:b] for a, b in clip_ranges(usable)]


def paired_band_offset(blocks):
    taper = np.hanning(WINDOW)[None, :, None]
    spectra = [np.abs(np.fft.rfft(block * taper, axis=1))**2 for block in blocks]
    fine = np.concatenate(spectra)[:, 1000:8000].reshape(-1, 35, 200, 2).sum(axis=2)
    db = 10 * np.log10(np.maximum(fine, 1))
    differences = db[:, :, 0] - db[:, :, 1]
    return np.median(differences - differences.mean(axis=1, keepdims=True), axis=0)


def fit_correction(offsets):
    offset = np.median(offsets, axis=0)
    padded = np.pad(offset, (1, 1), mode="edge")
    smooth = (padded[:-2] + 2*padded[1:-1] + padded[2:]) / 4
    return np.clip(smooth, -20, 20)


def correct_arrays(blocks, correction_db):
    frequencies = np.fft.rfftfreq(WINDOW, 1 / SAMPLE_RATE)
    corrections = np.interp(frequencies, CENTERS, correction_db)
    amplitude = 10 ** (corrections / 20)
    return [np.fft.irfft(np.fft.rfft(block, axis=1) * amplitude, n=WINDOW, axis=1).ravel()
            for block in blocks]


def evaluate(archive_path, quality_path, features_path, output):
    rows = read_quality(quality_path)
    with np.load(features_path) as dat:
        x, y, groups = (dat[key] for key in (CANDIDATE.features, "labels", "batches"))
    offsets = {}
    pairs = {}
    with ZipFile(archive_path, metadata_encoding="gbk") as archive:
        for index, row in enumerate(rows, 1):
            blocks = paired_blocks(archive, row)
            if blocks:
                offsets[row["record_id"]] = paired_band_offset(blocks)
                pairs[row["record_id"]] = row
            if index % 150 == 0:
                print(f"双声道质检 {index}/{len(rows)}，可用 {len(pairs)}", flush=True)
        metrics, comparisons, curves, counts, paired_features = [], [], [], [], []
        for batch in np.unique(groups):
            retained = [row for row in pairs.values() if row["batch"] == batch]
            reference = [offsets[ident] for ident, row in pairs.items() if row["batch"] != batch]
            for label in LABELS:
                total = sum(row["batch"] == batch and row["label"] == label for row in rows)
                valid = sum(row["label"] == label for row in retained)
                counts.append({"batch": batch, "label": label, "raw_recordings": total,
                               "paired_usable": valid, "coverage": valid / total if total else ""})
            if len({row["label"] for row in retained}) < 2 or not reference:
                continue
            correction = fit_correction(reference)
            curves.extend({"batch": batch, "frequency_hz": hz, "correction_db": val,
                           "training_pairs": len(reference)} for hz, val in zip(CENTERS, correction, strict=True))
            train = groups != batch
            model = fit(CANDIDATE, x[train], y[train], groups[train])
            vectors = []
            for row in retained:
                blocks = paired_blocks(archive, row)
                c0 = [b[:, :, 0].ravel() for b in blocks]
                c1 = [b[:, :, 1] for b in blocks]
                vectors.append([features(c0)[CANDIDATE.features],
                                features([b.ravel() for b in c1])[CANDIDATE.features],
                                features(correct_arrays(c1, correction))[CANDIDATE.features]])
            matrix = np.asarray(vectors)
            estimates = np.stack([score(model, matrix[:, i]) for i in range(3)], axis=1)
            labels = np.array([int(row["label"] == LABELS[1]) for row in retained])
            paired_features.extend((row["record_id"], row["batch"], label, value[0], value[1])
                                   for row, label, value in zip(retained, labels, matrix, strict=True))
            for row, values in zip(retained, estimates, strict=True):
                comparisons.append({**{key: row[key] for key in ("batch", "label", "record_id")},
                                    **dict(zip(DETAILS[3:], values, strict=True))})
            for i, method in enumerate(("同段ch0", "未校准ch1", "频带校准ch1")):
                values = estimates[:, i]
                n0, n1 = int(np.sum(labels == 0)), int(np.sum(labels == 1))
                metrics.append({"batch": batch, "method": method, "train_reference_recordings": len(reference),
                                "paired_count": len(labels), "normal_count": n0, "slag_count": n1,
                                "auc": roc_auc_score(labels, values),
                                "partial_auc_at_15pct": roc_auc_score(labels, values, max_fpr=0.15),
                                "false_alarms_at_half": int(np.sum((labels == 0) & (values >= 0.5))),
                                "misses_at_half": int(np.sum((labels == 1) & (values < 0.5)))})
            print(f"完成 {batch}，有效同刀双通道 {len(retained)}，校准仅用其它批次 {len(reference)} 条", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"同刀通道覆盖.csv", COVERAGE, counts)
    write_csv(output/"通道校准回放.csv", METRICS, metrics)
    write_csv(output/"校准逐录音.csv", DETAILS, comparisons)
    write_csv(output/"留批参考频响.csv", ("batch", "frequency_hz", "correction_db", "training_pairs"), curves)
    if paired_features:
        ids, dates, targets, reference, alternate = zip(*paired_features, strict=True)
        np.savez_compressed(output/"同刀特征.npz", records=np.asarray(ids), labels=np.asarray(targets),
                            batches=np.asarray(dates), channel0=np.stack(reference), channel1=np.stack(alternate))
        compare_joint_training(features_path, output)


def compare_joint_training(features_path, output):
    with np.load(features_path) as vectors:
        x, y, groups = (vectors[k] for k in (CANDIDATE.features, "labels", "batches"))
    with np.load(output/"同刀特征.npz") as pairs:
        c0, c1, paired_groups, paired_y = (pairs[k] for k in ("channel0", "channel1", "batches", "labels"))
    rows = []
    for batch in np.unique(groups):
        keep = groups != batch
        pair_keep = paired_groups != batch
        models = {
            "单通道": fit(CANDIDATE, x[keep], y[keep], groups[keep]),
            "加入ch1": fit(CANDIDATE, np.vstack((x[keep], c1[pair_keep])),
                           np.r_[y[keep], paired_y[pair_keep]],
                           np.r_[np.char.add(groups[keep], "/0"), np.char.add(paired_groups[pair_keep], "/1")]),
            "仅用双通道配对": fit(CANDIDATE, np.vstack((c0[pair_keep], c1[pair_keep])),
                                np.r_[paired_y[pair_keep], paired_y[pair_keep]],
                                np.r_[np.char.add(paired_groups[pair_keep], "/0"),
                                      np.char.add(paired_groups[pair_keep], "/1")]),
        }
        sets = {"所有ch0": (x[~keep], y[~keep]),
                "同段ch0": (c0[~pair_keep], paired_y[~pair_keep]),
                "同段ch1": (c1[~pair_keep], paired_y[~pair_keep])}
        for method, model in models.items():
            for test_set, (data, labels) in sets.items():
                if len(np.unique(labels)) < 2:
                    continue
                estimates = score(model, data)
                rows.append({"batch": batch, "method": method, "test_set": test_set, "test_count": len(labels),
                             "auc": roc_auc_score(labels, estimates),
                             "partial_auc_at_15pct": roc_auc_score(labels, estimates, max_fpr=0.15)})
    write_csv(output/"通道共训回放.csv", ("batch", "method", "test_set", "test_count", "auc",
                                         "partial_auc_at_15pct"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "quality", "features", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evaluate(args.archive, args.quality, args.features, args.output)
