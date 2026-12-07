"""Check legacy cut boundaries and export verified or review-only audio."""

import argparse
import csv
import io
import json
import math
import wave
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from 切割切片 import SAMPLE_RATE, WINDOW, clip_ranges, write_csv


# This cap was observed repeatedly on the two legacy batches before full scale.
LEGACY_CEILING = 1_011_276_400
LOG_FIELDS = ("TimeMs", "系统运动状态", "切割气体气压", "X轴反馈速度", "Y轴反馈速度")
FRAME_SECONDS = 0.02
FRAME = round(FRAME_SECONDS * SAMPLE_RATE)
REVIEW_COLUMNS = (
    "batch", "wav", "label", "status", "reason", "annotation_start_s", "annotation_end_s",
    "motion_start_s", "motion_end_s", "acoustic_offset_s", "acoustic_drop_db",
    "core_start_s", "core_end_s", "ch0_ceiling_points", "ch1_ceiling_points", "clip_count",
)
CLIP_COLUMNS = (
    "batch", "wav", "label", "status", "file_path", "start_sample", "end_sample_exclusive",
    "start_s", "end_s", "duration_s",
)
VALIDATION_COLUMNS = (
    "batch", "wav", "status", "annotation_start_s", "annotation_end_s",
    "estimated_start_s", "estimated_end_s",
)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2], strict=True)


def read_pcm(blob):
    with wave.open(io.BytesIO(blob), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (SAMPLE_RATE, 2, 4):
            raise ValueError("WAV格式与已核验的双声道PCM格式不符")
        frames = audio.readframes(audio.getnframes())
        if len(frames) != audio.getnframes() * 8:
            raise ValueError("WAV数据提前结束")
    return np.frombuffer(frames, dtype="<i4").reshape(-1, 2)


def motion_interval(blob):
    reader = csv.reader(io.StringIO(blob.decode("utf-8-sig").replace("\r\r\n", "\n")))
    header = next(reader)
    indices = [header.index(field) for field in LOG_FIELDS]
    last_column = max(indices)
    values = np.asarray([
        tuple(float(row[col]) for col in indices) for row in reader if len(row) > last_column
    ])
    if values.ndim != 2 or not np.isfinite(values).all():
        return None
    ms, state, pressure, speed_x, speed_y = values.T
    if np.any(np.diff(ms) < 0):
        return None
    times = ms / 1000
    speed = np.hypot(speed_x, speed_y)
    working_state = state == 3
    typical = speed[working_state & (speed >= 500_000)]
    if len(typical) < 150:
        return None
    pressure_low, pressure_high = np.percentile(pressure, [10, 90])
    if pressure_high - pressure_low < 1:
        return None
    speed_gate = max(500_000, 0.60 * np.median(typical))
    active = working_state & (speed >= speed_gate) & (pressure > (pressure_high + pressure_low) / 2)
    for a, b in runs(~active):
        if a and b < len(active) and times[b] - times[a - 1] <= 0.07:
            active[a:b] = True
    candidates = [(times[a], times[b - 1]) for a, b in runs(active) if times[b - 1] - times[a] >= 1.4]
    if len(candidates) != 1:
        return None
    start, end = candidates[0]
    return (start, end) if 2.4 <= end - start <= 4.0 else None


def acoustic_core(samples, motion):
    start, stop = motion
    mono = samples[:len(samples) // FRAME * FRAME, 0].astype(np.float64).reshape(-1, FRAME)
    rms = 10 * np.log10(np.maximum(np.mean((mono / 2**31)**2, axis=1), 1e-20))
    indices = np.arange(len(rms))
    times = indices * FRAME_SECONDS
    candidates = indices[(np.abs(times - stop) <= 1.2) & (indices >= 12) & (indices <= len(rms) - 14)]
    if not len(candidates):
        return None, "找不到可交叉核验的收刀范围"
    drops = np.array([np.median(rms[i-10:i-2]) - np.median(rms[i+2:i+12]) for i in candidates])
    scores = drops - 3 * np.abs(times[candidates] - stop)
    best = int(np.argmax(scores))
    end_index = candidates[best]
    if drops[best] < 9:
        return None, "收刀声变化不足"
    competitors = scores[np.abs(candidates - end_index) >= round(0.38 / FRAME_SECONDS)]
    if len(competitors) and competitors.max() > scores[best] - 3:
        return None, "收刀声候选不唯一"
    shift = times[end_index] - stop
    # The end needs the larger margin because some air-flow tails outlast cutting.
    left, right = start + shift + 0.60, stop + shift - 0.95
    core = rms[(times >= left) & (times < right)]
    if left < 0 or right > times[-1] or right - left < 0.8 or len(core) == 0:
        return None, "保守取样后时长不足或超界"
    if np.percentile(core, 10) - np.median(rms[end_index+2:end_index+12]) < 6:
        return None, "核心段声能不连续"
    return (left, right, shift, drops[best]), ""


def save_clips(output, row, sample, interval, folder, identifier):
    left, right = interval
    first = math.ceil(left * SAMPLE_RATE)
    last = math.floor(right * SAMPLE_RATE)
    row.update(core_start_s=round(left, 5), core_end_s=round(right, 5), clip_count=0)
    section = sample[first:last]
    ceiling = (section >= LEGACY_CEILING) | (section <= -LEGACY_CEILING)
    for channel in range(2):
        row[f"ch{channel}_ceiling_points"] = int(ceiling[:, channel].sum())
    full = len(section) // WINDOW * WINDOW
    clean = ~ceiling[:full, 0].reshape(-1, WINDOW).any(axis=1)
    saved = []
    for i, (a, b) in enumerate(clip_ranges(clean), 1):
        relative = Path(folder) / f"{identifier}_{i:02}.wav"
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        begin = first + a * WINDOW
        end = first + b * WINDOW
        with wave.open(str(destination), "wb") as clip:
            clip.setparams((1, 4, SAMPLE_RATE, 0, "NONE", "not compressed"))
            clip.writeframes(sample[begin:end, 0].astype("<i4", copy=False).tobytes())
        saved.append({
            **{k: row[k] for k in ("batch", "wav", "label", "status")},
            "file_path": relative.as_posix(), "start_sample": begin, "end_sample_exclusive": end,
            "start_s": round(begin / SAMPLE_RATE, 8), "end_s": round(end / SAMPLE_RATE, 8),
            "duration_s": (b - a) / 10,
        })
    row["clip_count"] = len(saved)
    if not saved:
        row.update(status="需复核", reason="ch0没有达到0.5秒的连续未触顶窗口")
    return saved


def verify_annotated(new_zip, new_manifest, markups, output):
    with new_manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["annotation_member"] and r["machine_log_member"]]
    results = []
    with ZipFile(new_zip, metadata_encoding="gbk") as archive:
        for row in rows:
            motion = motion_interval(archive.read(row["machine_log_member"]))
            if not motion:
                continue
            wave_data = read_pcm(archive.read(row["wav_member"]))
            phase, _ = acoustic_core(wave_data, motion)
            if phase is None:
                continue
            start, end = (float(row[k]) for k in ("label_start_s", "label_end_s"))
            a, b, _, _ = phase
            status = "完全落在标签内" if start <= a < b <= end else "越出标签"
            results.append(dict(zip(VALIDATION_COLUMNS,
                                    (row["batch"], row["wav_member"], status, start, end, round(a, 5), round(b, 5)))))
    for audio, start, end in markups:
        motion = motion_interval(audio.with_suffix(".csv").read_bytes())
        phase = acoustic_core(read_pcm(audio.read_bytes()), motion)[0] if motion else None
        if phase:
            a, b, _, _ = phase
            status = "完全落在标签内" if start <= a < b <= end else "越出标签"
        else:
            a, b, status = "", "", "无充分证据"
        results.append(dict(zip(VALIDATION_COLUMNS, ("1027", audio.name, status, start, end, a, b))))
    write_csv(output / "自动候选核对.csv", VALIDATION_COLUMNS, results)
    return Counter((result["batch"], result["status"]) for result in results)


def collect_labelled(folder, output):
    rows, clips, markups = [], [], []
    for index, audio in enumerate(sorted(folder.glob("*.wav")), 1):
        annotation = audio.with_suffix(".json")
        row = {
            "batch": "1027", "wav": audio.name, "label": "挂渣" if "挂渣" in audio.name else "正常",
            "status": "需复核", "reason": "缺少人工切割区间标注",
        }
        rows.append(row)
        if not annotation.is_file():
            continue
        meta = json.loads(annotation.read_bytes())
        segments = meta["segments"]
        quality = [(i, span) for i, span in enumerate(segments) if span["label"] in ("正常", "挂渣")]
        if meta["file"] != audio.name or meta["samplerate"] != SAMPLE_RATE or len(quality) != 1:
            row["reason"] = "音频或标签对应关系需要核对"
            continue
        i, span = quality[0]
        start, end = float(span["start"]), float(span["end"])
        audio_data = read_pcm(audio.read_bytes())
        row.update(label=span["label"], annotation_start_s=start, annotation_end_s=end)
        if not (0 < start < end <= len(audio_data) / SAMPLE_RATE and 0 < i < len(segments)-1
                and segments[i-1]["label"] == segments[i+1]["label"] == "空闲"):
            row["reason"] = "人工区间缺穿孔侧或收刀侧边界，请按原始WAV时间重标"
            continue
        markups.append((audio, start, end))
        row.update(status="按人工区间导出", reason="按标注内缩两端各0.15秒")
        clips.extend(save_clips(output, row, audio_data, (start+0.15, end-0.15),
                                "1027人工标注片段", f"1027_{index:03}"))
    return rows, clips, markups


def collect_old_candidates(old_zip, output):
    rows, clips = [], []
    with ZipFile(old_zip, metadata_encoding="gbk") as archive:
        sources = sorted(name for name in archive.namelist() if name.lower().endswith(".wav"))
        for index, audio in enumerate(sources, 1):
            row = {"batch": "1103", "wav": audio, "label": "正常",
                   "status": "需复核", "reason": "缺少可靠的机床运动区间"}
            rows.append(row)
            motion = motion_interval(archive.read(audio[:-4] + ".csv"))
            if not motion:
                continue
            row.update(motion_start_s=round(motion[0], 5), motion_end_s=round(motion[1], 5))
            sample = read_pcm(archive.read(audio))
            phase, reason = acoustic_core(sample, motion)
            if phase is None:
                row["reason"] = reason
                continue
            a, b, shift, drop = phase
            row.update(status="候选待确认", reason="机床运动与收刀声交叉定位",
                       acoustic_offset_s=round(shift, 5), acoustic_drop_db=round(drop, 2))
            clips.extend(save_clips(output, row, sample, (a, b), "1103候选试听", f"1103_{index:03}"))
    return rows, clips


def main(options):
    options.output.mkdir(parents=True, exist_ok=False)
    labelled, verified, markups = collect_labelled(options.old_1027, options.output)
    older, proposed = collect_old_candidates(options.old_1103, options.output)
    write_csv(options.output / "旧高度区间复核.csv", REVIEW_COLUMNS, [*labelled, *older])
    write_csv(options.output / "旧高度切片清单.csv", CLIP_COLUMNS, [*verified, *proposed])
    print("旧批扫描", dict(Counter((r["batch"], r["status"]) for r in [*labelled, *older])), flush=True)
    print("实际切片", dict(Counter(r["status"] for r in [*verified, *proposed])), flush=True)
    print("带标签回查", dict(verify_annotated(options.new_zip, options.new_manifest, markups, options.output)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("new_zip", "new_manifest", "old_1027", "old_1103", "output"):
        parser.add_argument(argument, type=Path)
    main(parser.parse_args())
