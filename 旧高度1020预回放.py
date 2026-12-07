"""Locate conservative review clips in the 1020 normal-cut recordings."""

import argparse
import csv
import io
import re
from pathlib import Path
import wave

import numpy as np

from 旧高度复核 import LEGACY_CEILING, LOG_FIELDS, read_pcm, runs
from 切割切片 import SAMPLE_RATE, WINDOW, clip_ranges, write_csv
from 泛化模型 import load_model, score_files


COLUMNS = (
    "wav", "board_from_filename", "height_from_filename", "machine_start_s", "machine_end_s",
    "audio_anchor_s", "anchor_type", "clip_start_sample", "clip_end_sample_exclusive",
    "clip_start_s", "clip_end_s", "clip_path",
    "development_score", "development_threshold", "review_status",
)
FRAME = SAMPLE_RATE // 50


def machine_intervals(path):
    reader = csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig").replace("\r\r\n", "\n")))
    header = next(reader)
    cols = [header.index(field) for field in LOG_FIELDS]
    maximum = max(cols)
    data = np.asarray([tuple(float(row[c]) for c in cols) for row in reader if len(row) > maximum])
    milliseconds, state, pressure, vx, vy = data.T
    if not np.isfinite(data).all() or np.any(np.diff(milliseconds) < 0):
        return []
    speed = np.hypot(vx, vy)
    pressure_low, pressure_high = np.percentile(pressure, [10, 90])
    active = (state == 3) & (pressure > (pressure_low + pressure_high) / 2)
    working_speeds = speed[active & (speed > 500_000)]
    if len(working_speeds) < 150 or pressure_high - pressure_low < 1:
        return []
    pace = np.median(working_speeds)
    selected = active & (speed >= 0.75 * pace) & (speed <= 1.25 * pace)
    for a, b in runs(~selected):
        if a and b < len(selected) and milliseconds[b] - milliseconds[a - 1] <= 70:
            selected[a:b] = True
    return [(milliseconds[a] / 1000, milliseconds[b - 1] / 1000) for a, b in runs(selected)
            if 2400 <= milliseconds[b - 1] - milliseconds[a] <= 4000]


def audio_anchors(samples):
    blocks = samples[:len(samples)//FRAME*FRAME, 0].reshape(-1, FRAME)
    time = np.arange(len(blocks)) * FRAME / SAMPLE_RATE
    mask = ((blocks <= -LEGACY_CEILING) | (blocks >= LEGACY_CEILING)).any(axis=1)
    onset = [time[a] for a, b in runs(mask) if b - a >= 8]
    rms = 10*np.log10(np.maximum(np.mean((blocks.astype(np.float64) / 2**31)**2, axis=1), 1e-20))
    quiet, active = np.percentile(rms, [10, 90])
    threshold = (quiet + active) / 2
    long_activities = [(a, b) for a, b in runs(rms > threshold) if b - a >= 100 and b < len(time)]
    ending = [time[b] for a, b in long_activities]
    return [(t, "触顶突发起点") for t in onset] + [(t, "连续声结束") for t in ending]


def export_core(samples, output, file_key, interval, anchor):
    begin, end = interval
    delta = anchor - end
    first = round((begin + max(delta, 0) + 0.55) * SAMPLE_RATE)
    limit = round((end + min(delta, 0) - 0.55) * SAMPLE_RATE)
    if first < 0 or limit > len(samples) or limit - first < WINDOW * 5:
        return []
    windows = samples[first:first + ((limit - first)//WINDOW)*WINDOW, 0].reshape(-1, WINDOW)
    uncut = ~((windows >= LEGACY_CEILING) | (windows <= -LEGACY_CEILING)).any(axis=1)
    clips = []
    for index, (a, b) in enumerate(clip_ranges(uncut), 1):
        relative = Path("正常候选试听") / f"{file_key}_{index:02}.wav"
        dest = output / relative
        dest.parent.mkdir(exist_ok=True)
        with wave.open(str(dest), "wb") as clip:
            clip.setparams((1, 4, SAMPLE_RATE, 0, "NONE", "not compressed"))
            clip.writeframes(windows[a:b].astype("<i4", copy=False).tobytes())
        clips.append((relative, first + a*WINDOW, first + b*WINDOW))
    return clips


def preview(raw, output, models):
    candidates = []
    for filename in sorted(raw.glob("*.wav")):
        if "切的好" not in filename.name:
            continue
        board = re.search(r"\b([AB])\b|([AB])板", filename.name)
        if board:
            candidates.append((filename, board[1] or board[2]))
    if not candidates:
        raise ValueError("找不到 1020 A、B 板的正常对照录音")
    output.mkdir(parents=True, exist_ok=False)
    loaded = [(model["method"], model) for model in map(load_model, models)]
    results = []
    for index, (filename, board) in enumerate(candidates, 1):
        samples = read_pcm(filename.read_bytes())
        anchors = audio_anchors(samples)
        intervals = machine_intervals(filename.with_suffix(".csv"))
        meta = {
            "wav": filename.name, "board_from_filename": board,
            "height_from_filename": "档名标记降高度" if "降高度" in filename.name else "档名未标高度",
        }
        if not intervals:
            results.append({**meta, "review_status": "待核对逐刀机床区间"})
        for n, (start, end) in enumerate(intervals, 1):
            row = {**meta, "machine_start_s": start, "machine_end_s": end}
            nearby = [(t, kind) for t, kind in anchors if abs(t-end) <= 0.65]
            if not nearby:
                results.append({**row, "review_status": "待核对收刀音频时间"})
                continue
            t, kind = min(nearby, key=lambda x: abs(x[0]-end))
            row.update(audio_anchor_s=round(t, 4), anchor_type=kind)
            saved = export_core(samples, output, f"review_{index:02}_{n:02}", (start,end), t)
            if not saved:
                results.append({**row, "review_status": "稳定段削波或长度不足，待复核"})
                continue
            scores = [score_files(model, [output/path for path, _, _ in saved]) for _, model in loaded]
            for path, a, b in saved:
                results.append({
                    **row, "clip_path": path.as_posix(), "clip_start_sample": a,
                    "clip_end_sample_exclusive": b,
                    "clip_start_s": round(a/SAMPLE_RATE, 8), "clip_end_s": round(b/SAMPLE_RATE, 8),
                    "review_status": "候选，待核对逐刀区间",
                    "development_score": " / ".join(f"{name}={value:.6f}" for (name, _),value in zip(loaded,scores)),
                    "development_threshold": " / ".join(f"{name}={m['development_threshold']:.6f}" for name,m in loaded),
                })
    write_csv(output/"1020正常切割候选.csv", COLUMNS, results)
    print("录音数",len(candidates),"候选片段数",sum(bool(r.get("clip_path")) for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    preview(args.raw,args.output,args.models)
