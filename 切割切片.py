"""Extract conservative, unclipped cutting audio from the annotated backplate ZIP."""

import argparse
import csv
import json
import math
import wave
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np


LABELS = {"正常", "挂渣", "分层"}
BATCHES = {"1104", "1110", "1112", "1113"}
SAMPLE_RATE = 192_000
WINDOW = SAMPLE_RATE // 10
GUARD = int(0.15 * SAMPLE_RATE)
MIN_RUN = 5
PCM_LIMIT = 2**31
BATCH_CEILING = 638_072_308
BANDS = tuple(range(10, 81, 10))
FEATURES = [
    f"{kind}_{lo}_{hi}_{stat}"
    for kind in ("absolute", "relative")
    for lo, hi in zip(BANDS, BANDS[1:])
    for stat in ("median", "iqr")
]
FILE_COLUMNS = (
    "record_id", "batch", "wav_member", "annotation_member", "machine_log_member",
    "label", "status", "note", "sample_rate", "wav_seconds", "label_start_s",
    "label_end_s", "core_start_s", "core_end_s", "ch0_peak_dbfs", "ch1_peak_dbfs",
    "ch0_hard_clip_points", "ch1_hard_clip_points", "ch0_ceiling_points",
    "ch1_ceiling_points", "core_windows", "clean_ch0_windows", "export_windows",
    "clip_count",
)
CLIP_COLUMNS = (
    "record_id", "batch", "label", "clip_path", "wav_member", "start_sample",
    "end_sample_exclusive", "start_s", "end_s", "duration_s", "windows",
)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def quality_features(windows):
    taper = np.hanning(WINDOW)
    waveforms = windows.astype(np.float64) / PCM_LIMIT
    waveforms -= waveforms.mean(axis=1, keepdims=True)
    fft = np.fft.rfft(waveforms * taper, axis=1)
    power = 2 * (fft.real**2 + fft.imag**2) / (WINDOW * (taper @ taper))
    band_power = np.stack(
        [power[:, lo * 100:hi * 100].sum(axis=1) for lo, hi in zip(BANDS, BANDS[1:])],
        axis=1,
    )
    absolute = 10 * np.log10(np.maximum(band_power, 1e-24))
    relative = absolute - 10 * np.log10(np.maximum(band_power.sum(axis=1, keepdims=True), 1e-24))
    quantiles = np.percentile(np.column_stack((absolute, relative)), [25, 50, 75], axis=0)
    values = np.column_stack((quantiles[1], quantiles[2] - quantiles[0])).ravel()
    return dict(zip(FEATURES, np.round(values, 6), strict=True))


def clip_ranges(clean):
    edges = np.flatnonzero(np.diff(np.r_[False, clean, False]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= MIN_RUN]


def annotate(archive, item, names, index):
    relative = PurePosixPath(item.filename)
    annotation = str(relative.with_suffix(".json"))
    machine_log = str(relative.with_suffix(".csv"))
    batch = relative.parts[1]
    row = {
        "record_id": f"{batch}_{index:04}", "batch": batch, "wav_member": item.filename,
        "annotation_member": annotation if annotation in names else "",
        "machine_log_member": machine_log if machine_log in names else "",
        "status": "需复核", "note": "",
    }
    if annotation not in names:
        row["note"] = "缺少原始区间标注"
        return row, None
    data = json.loads(archive.read(annotation))
    labels = [s for s in data["segments"] if s["label"] in LABELS]
    if data["file"] != relative.name or len(labels) != 1:
        row["note"] = "标注的原始文件名或有效质量区间需要核验"
        return row, None
    section = labels[0]
    start = float(section["start"])
    end = float(section["end"])
    row.update(label=section["label"], label_start_s=start, label_end_s=end)
    with archive.open(item) as source, wave.open(source, "rb") as wav:
        rate = wav.getframerate()
        total = wav.getnframes()
        row.update(sample_rate=rate, wav_seconds=round(total / rate, 6))
        if (rate, wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 2, 4):
            row["note"] = "采样格式与本批已核验的格式不一致"
            return row, None
        if data["samplerate"] != rate or not (0 <= start < end <= total / rate):
            row["note"] = "标注时间或采样率与原始音频不一致"
            return row, None
        begin = math.ceil(start * rate) + GUARD
        finish = math.floor(end * rate) - GUARD
        window_count = (finish - begin) // WINDOW
        if window_count < MIN_RUN:
            row["note"] = "边界缓冲后不足0.5秒"
            return row, None
        wav.setpos(begin)
        chunk = wav.readframes(window_count * WINDOW)
        if len(chunk) != window_count * WINDOW * 8:
            raise ValueError("原始音频提前结束")
    samples = np.frombuffer(chunk, dtype="<i4").reshape(window_count, WINDOW, 2)
    ceiling = (samples <= -BATCH_CEILING) | (samples >= BATCH_CEILING)
    hard = (samples == -PCM_LIMIT) | (samples == PCM_LIMIT - 1)
    clean = ~ceiling[:, :, 0].any(axis=1)
    peaks = np.max(np.abs(samples.astype(np.float64)), axis=(0, 1)) / PCM_LIMIT
    row.update(
        core_start_s=round(begin / SAMPLE_RATE, 8),
        core_end_s=round((begin + window_count * WINDOW) / SAMPLE_RATE, 8),
        core_windows=window_count,
        clean_ch0_windows=int(clean.sum()),
    )
    for channel in range(2):
        prefix = f"ch{channel}"
        row[f"{prefix}_peak_dbfs"] = round(20 * math.log10(float(peaks[channel])), 4) if peaks[channel] else ""
        row[f"{prefix}_ceiling_points"] = int(ceiling[:, :, channel].sum())
        row[f"{prefix}_hard_clip_points"] = int(hard[:, :, channel].sum())
    ranges = clip_ranges(clean)
    if not ranges:
        row["status"] = "无合格连续片段"
        row["note"] = "ch0没有达到0.5秒的连续未触顶窗口"
        row.update(export_windows=0, clip_count=0)
        return row, None
    row["status"] = "已切片"
    row.update(export_windows=sum(b - a for a, b in ranges), clip_count=len(ranges))
    return row, (begin, samples[:, :, 0], ranges)


def export_clips(output, row, prepared):
    origin, channel, ranges = prepared
    files = []
    for index, (a, b) in enumerate(ranges, 1):
        clip_path = Path("稳定切割片段") / row["batch"] / f'{row["record_id"]}_{index:02}.wav'
        target = output / clip_path
        target.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(target), "wb") as clip:
            clip.setparams((1, 4, SAMPLE_RATE, 0, "NONE", "not compressed"))
            clip.writeframes(channel[a:b].astype("<i4", copy=False).tobytes())
        start = origin + a * WINDOW
        end = origin + b * WINDOW
        files.append({
            "record_id": row["record_id"], "batch": row["batch"], "label": row["label"],
            "clip_path": clip_path.as_posix(), "wav_member": row["wav_member"],
            "start_sample": start, "end_sample_exclusive": end,
            "start_s": round(start / SAMPLE_RATE, 8), "end_s": round(end / SAMPLE_RATE, 8),
            "duration_s": (b - a) / 10, "windows": b - a,
        })
    return files, quality_features(np.concatenate([channel[a:b] for a, b in ranges]))


def process(source, output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "稳定切割片段").exists():
        raise FileExistsError("输出目录已有切片。请使用新的输出目录，以免混入旧结果。")
    all_rows, clips, features = [], [], []
    with ZipFile(source, metadata_encoding="gbk") as archive:
        names = archive.NameToInfo
        sources = []
        noise = 0
        for item in archive.infolist():
            path = PurePosixPath(item.filename)
            if path.suffix.lower() != ".wav" or len(path.parts) < 3:
                continue
            if path.parts[1] == "1113-噪声数据":
                noise += 1
            elif len(path.parts) == 4 and path.parts[1] in BATCHES and path.parts[2] == "原始数据":
                sources.append(item)
        if not sources:
            raise ValueError("压缩包中没有找到预期目录结构的原始切割 WAV")
        for index, item in enumerate(sources, 1):
            row, samples = annotate(archive, item, names, index)
            all_rows.append(row)
            if samples is not None:
                saved, vector = export_clips(output, row, samples)
                clips.extend(saved)
                features.append({**{k: row[k] for k in ("record_id", "batch", "label")}, **vector})
            if index % 100 == 0 or index == len(sources):
                print(f"扫描 {index}/{len(sources)}，已输出 {len(clips)} 个连续片段", flush=True)
    write_csv(output / "原始录音质检.csv", FILE_COLUMNS, all_rows)
    write_csv(output / "切片清单.csv", CLIP_COLUMNS, clips)
    write_csv(output / "录音级特征.csv", ("record_id", "batch", "label", *FEATURES), features)
    print("录音状态", dict(Counter(row["status"] for row in all_rows)))
    print("处理范围外的噪声对照", noise)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    process(options.archive, options.output)
