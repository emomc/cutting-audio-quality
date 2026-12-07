"""Convert a paired acquisition manifest and manually labelled raw WAVs into evaluation clips."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import math
from pathlib import Path
import wave

import numpy as np

from 切割切片 import GUARD, PCM_LIMIT, SAMPLE_RATE, WINDOW, clip_ranges, write_csv
from 泛化升级 import LABELS


FIELDS = (
    "role", "batch", "board_id", "cut_id", "pairing_mode", "physical_cut_id",
    "installation_id", "label", "wav_path", "channel",
    "stable_start_s", "stable_end_s", "distance_mm", "angle_deg", "sensor_model", "gain_db",
    "head_id", "material", "thickness_mm", "power_kw", "gas", "speed_m_min", "focus_mm",
    "clip_ceiling", "gas_pressure_bar", "acquired_at", "recipe_id",
)
OPTIONAL_FIELDS = ("clip_ceiling", "gas_pressure_bar", "acquired_at", "recipe_id")
SINGLE_FIELDS = tuple(field for field in FIELDS if field not in ("pairing_mode", "physical_cut_id"))
PROCESS_FIELDS = ("material", "thickness_mm", "power_kw", "gas", "speed_m_min", "focus_mm")
HARDWARE_FIELDS = ("distance_mm", "angle_deg", "sensor_model", "gain_db", "head_id")
BLIND_COLUMNS = ("batch", "board_id", "cut_id", "record_id", "installation_id", "label", "clip_path",
                 "clip_start_sample", "clip_end_sample_exclusive")
TRAIN_COLUMNS = (*BLIND_COLUMNS, "pairing_mode", "physical_cut_id", "alignment_origin_sample")
QC_COLUMNS = (*FIELDS, "raw_peak_abs", "flagged_windows", "saved_windows", "clip_count", "status")


@dataclass(frozen=True)
class Recording:
    raw: dict[str, str]
    path: Path
    id: str
    channel: int
    start: float
    end: float
    ceiling: int | None

    def trial_cut(self):
        fields = ("batch", "board_id", "cut_id") if self.raw["pairing_mode"] == "single" else ("batch", "cut_id")
        return "/".join(self.raw[key] for key in fields)

    def matched_values(self):
        return tuple(self.raw[k] for k in ("batch", "board_id", "cut_id", "label", "pairing_mode", *PROCESS_FIELDS))


def capture_time(value):
    try:
        stamp = datetime.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise ValueError("acquired_at 需要带时区的 ISO 日期和时间") from error
    if stamp.utcoffset() is None:
        raise ValueError("acquired_at 需要带时区的 ISO 日期和时间")
    return stamp


def read_acquisition(path, *, labels=LABELS, allow_adaptation=False):
    entries = []
    roles = ("train", "calibration", "test", "adaptation") if allow_adaptation else ("train", "calibration", "test")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = set(reader.fieldnames or ())
        single = "pairing_mode" not in header
        expected = set(SINGLE_FIELDS) - {"channel"} if single else set(FIELDS)
        if not (expected - set(OPTIONAL_FIELDS)).issubset(header):
            raise ValueError("采集清单缺字段，可用 template 命令生成标准表头")
        for number, row in enumerate(reader, 2):
            values = {k: (row.get(k) or "").strip() for k in FIELDS}
            if single:
                values.update(pairing_mode="single", physical_cut_id=values["cut_id"])
            if values["pairing_mode"] == "single":
                values["physical_cut_id"] = values["physical_cut_id"] or values["cut_id"]
                values["channel"] = values["channel"] or "0"
            if not all(values[k] for k in FIELDS if k not in OPTIONAL_FIELDS):
                raise ValueError(f"第 {number} 行缺少采集信息")
            if values["role"] not in roles or values["label"] not in labels:
                raise ValueError(f"第 {number} 行的用途或质检标签无效")
            if values["acquired_at"]:
                try:
                    values["acquired_at"] = capture_time(values["acquired_at"]).isoformat()
                except ValueError as error:
                    raise ValueError(f"第 {number} 行 {error}") from error
            if values["pairing_mode"] not in ("single", "simultaneous", "matched_repeats"):
                raise ValueError(f"第 {number} 行的配对方式无效")
            if values["role"] == "train" and values["pairing_mode"] == "matched_repeats":
                raise ValueError(f"第 {number} 行可按单传感器独立录音登记，配对训练需同刀同步")
            if values["role"] == "calibration" and values["label"] != LABELS[0]:
                raise ValueError(f"第 {number} 行的校准样本需要实物确认正常")
            keys = ("stable_start_s", "stable_end_s", "distance_mm", "angle_deg", "gain_db",
                    "thickness_mm", "power_kw", "speed_m_min", "focus_mm")
            nums = {k: float(values[k]) for k in keys}
            if not all(math.isfinite(value) for value in nums.values()):
                raise ValueError(f"第 {number} 行有无效数值")
            for k in keys[2:]:
                values[k] = str(nums[k])
            if values["gas_pressure_bar"]:
                pressure = float(values["gas_pressure_bar"])
                if not math.isfinite(pressure) or pressure <= 0:
                    raise ValueError(f"第 {number} 行的气压无效")
                values["gas_pressure_bar"] = str(pressure)
            channel = int(values["channel"])
            ceiling = int(values["clip_ceiling"]) if values["clip_ceiling"] else None
            a, b = nums["stable_start_s"], nums["stable_end_s"]
            if not (0 <= a < b and channel >= 0 and nums["distance_mm"] > 0
                    and (ceiling is None or 0 < ceiling < PCM_LIMIT)):
                raise ValueError(f"第 {number} 行的区间、声道、距离或削波阈值无效")
            fields = ("batch", "cut_id", "installation_id") if values["pairing_mode"] != "single" else (
                "batch", "board_id", "cut_id", "installation_id"
            )
            key = "\x1f".join(values[k] for k in fields)
            ident = sha256(key.encode()).hexdigest()[:20]
            entries.append(Recording(values, (path.parent/values["wav_path"]).resolve(),
                                     ident, channel, a, b, ceiling))
    return entries


def check_pairs(entries, *, fixed_training_positions=True):
    pairs = defaultdict(list)
    board_roles = {}
    physical_trials = {}
    hardware = {}
    recipes = {}
    for entry in entries:
        role, board = entry.raw["role"], entry.raw["board_id"]
        installation = entry.raw["installation_id"]
        if board_roles.setdefault(board, role) != role:
            raise ValueError("训练板、校准板和盲测板必须各自独立")
        single = entry.raw["pairing_mode"] == "single"
        physical = ((entry.raw["batch"], board, entry.raw["physical_cut_id"]) if single
                    else (entry.raw["batch"], entry.raw["physical_cut_id"]))
        identity = (role, board, entry.trial_cut())
        if physical_trials.setdefault(physical, identity) != identity:
            raise ValueError(f"同一实物切割号 {entry.raw['physical_cut_id']} 被编入多个轨迹或用途")
        config = tuple(entry.raw[k] for k in HARDWARE_FIELDS)
        if hardware.setdefault(installation, config) != config:
            raise ValueError(f"安装编号 {installation} 对应多套采集配置，请分别编号")
        recipe = entry.raw.get("recipe_id", "")
        if recipe:
            process = tuple(entry.raw[k] for k in (*PROCESS_FIELDS, "gas_pressure_bar"))
            if recipes.setdefault((installation, recipe), process) != process:
                raise ValueError(f"安装 {installation} 的工艺编号 {recipe} 对应多套工艺参数")
        if role != "calibration" or single:
            pairs[role, entry.trial_cut()].append(entry)
    if len({entry.id for entry in entries}) != len(entries):
        raise ValueError("同一批次、轨迹和安装位置有重复记录")
    spans = defaultdict(list)
    for entry in entries:
        spans[entry.path, entry.channel].append((entry.start, entry.end))
    for source, intervals in spans.items():
        ordered = sorted(intervals)
        if any(b[0] < a[1] for a, b in zip(ordered, ordered[1:])):
            raise ValueError(f"原始录音 {source[0].name} 的同一声道区间被重复登记")
    training_positions = {entry.raw["installation_id"] for entry in entries
                          if entry.raw["role"] == "train" and entry.raw["pairing_mode"] != "single"}
    for (role, cut), pair in pairs.items():
        if any(entry.raw["pairing_mode"] == "single" for entry in pair):
            if len(pair) != 1:
                raise ValueError(f"单传感器轨迹 {cut} 仅应登记一路录音")
            continue
        actual = {entry.raw["installation_id"] for entry in pair}
        if len(actual) < 2:
            raise ValueError(f"轨迹 {cut} 缺配对安装位置")
        if role == "train" and fixed_training_positions and (len(actual) != 2 or actual != training_positions):
            raise ValueError(f"训练轨迹 {cut} 需要对应两路录音")
        if len({entry.matched_values() for entry in pair}) != 1:
            raise ValueError(f"轨迹 {cut} 的材料、切割工艺或质检标签不一致")
        pressures = {entry.raw["gas_pressure_bar"] for entry in pair if entry.raw["gas_pressure_bar"]}
        if len(pressures) > 1:
            raise ValueError(f"轨迹 {cut} 的配对气压记录不一致")
        distinct_cuts = len({entry.raw["physical_cut_id"] for entry in pair})
        simultaneous = pair[0].raw["pairing_mode"] == "simultaneous"
        if distinct_cuts != (1 if simultaneous else len(pair)):
            raise ValueError(f"轨迹组 {cut} 的实物切割号与配对方式不一致")
        if simultaneous and len({entry.raw["head_id"] for entry in pair}) != 1:
            raise ValueError(f"同一刀同步录音应对应同一激光头：{cut}")
        if role == "train" and len({entry.path for entry in pair}) == 1:
            if len({entry.start for entry in pair}) != 1:
                raise ValueError(f"同一原始 WAV 的同步通道需要同一稳定切割起点：{cut}")


def shared_recording_limits(entries):
    limits = {}
    for entry in entries:
        if entry.raw["pairing_mode"] == "simultaneous":
            key = (entry.trial_cut(), entry.path)
            start, end = limits.get(key, (entry.start, entry.end))
            limits[key] = (max(start, entry.start), min(end, entry.end))
    return limits


def recording_spans(entries):
    """Record file identity and annotated time ranges, even for renamed WAVs."""
    fingerprints = {}
    spans = []
    for entry in entries:
        if entry.path not in fingerprints:
            try:
                digest = sha256()
                with entry.path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                fingerprints[entry.path] = digest.hexdigest()
            except OSError:
                fingerprints[entry.path] = None
        source = fingerprints[entry.path]
        if source is not None:
            spans.append({"record_id": entry.id, "file_sha256": source, "channel": entry.channel,
                          "start_s": entry.start, "end_s": entry.end})
    return spans


def check_recording_spans(*datasets):
    sources = defaultdict(list)
    for dataset in datasets:
        for span in dataset:
            sources[span["file_sha256"], span["channel"]].append(span)
    for spans in sources.values():
        ordered = sorted(spans, key=lambda span: span["start_s"])
        for first, second in zip(ordered, ordered[1:]):
            if second["start_s"] < first["end_s"]:
                raise ValueError(f"相同 WAV 内容的同一声道区间重叠：{first['record_id']}、{second['record_id']}")


def sample_region(path, start, end, channel):
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != SAMPLE_RATE or wav.getsampwidth() != 4:
            raise ValueError("原始音频需要192 kHz 32位PCM")
        channels = wav.getnchannels()
        if not (0 <= start < end <= wav.getnframes() / SAMPLE_RATE and 0 <= channel < channels):
            raise ValueError("人工切割区间或通道超出原始录音")
        first = math.ceil(start * SAMPLE_RATE) + GUARD
        last = math.floor(end * SAMPLE_RATE) - GUARD
        windows = max(0, (last - first) // WINDOW)
        if not windows:
            return np.empty((0, WINDOW), dtype="<i4")
        wav.setpos(first)
        payload = wav.readframes(windows * WINDOW)
    if len(payload) != windows * WINDOW * channels * 4:
        raise ValueError("PCM数据提前结束")
    return np.frombuffer(payload, dtype="<i4").reshape(windows, WINDOW, channels)[:, :, channel]


def clipped_samples(pcm, ceiling):
    flat = pcm.reshape(-1)
    clipped = (flat == -PCM_LIMIT) | (flat == PCM_LIMIT - 1)
    if ceiling is not None:
        clipped |= (flat <= -ceiling) | (flat >= ceiling)
    for extreme in (int(flat.min()), int(flat.max())):
        if extreme:
            hits = flat == extreme
            indices = np.flatnonzero(hits[2:] & hits[1:-1] & hits[:-2])
            clipped[indices] = clipped[indices + 1] = clipped[indices + 2] = True
    return clipped.reshape(pcm.shape)


def export_record(entry, output):
    row = {**entry.raw, "status": "合格", "raw_peak_abs": "", "flagged_windows": "",
           "saved_windows": 0, "clip_count": 0}
    try:
        pcm = sample_region(entry.path, entry.start, entry.end, entry.channel)
    except (OSError, EOFError, ValueError, wave.Error) as error:
        row["status"] = f"待复核：{error}"
        return row, []
    if not pcm.size or not pcm.any():
        row["status"] = "待复核：核心区间为空或静音"
        return row, []
    flat = pcm.reshape(-1)
    lo, hi = int(flat.min()), int(flat.max())
    clean = ~clipped_samples(pcm, entry.ceiling).any(axis=1)
    paths = []
    for index, (a, b) in enumerate(clip_ranges(clean), 1):
        path = Path("稳定切割片段") / f"{entry.id}_{index:02}.wav"
        (output/path).parent.mkdir(exist_ok=True)
        with wave.open(str(output/path), "wb") as target:
            target.setparams((1, 4, SAMPLE_RATE, 0, "NONE", "not compressed"))
            target.writeframes(pcm[a:b].astype("<i4", copy=False).tobytes())
        first = math.ceil(entry.start * SAMPLE_RATE) + GUARD
        paths.append({"clip_path": path.as_posix(), "clip_start_sample": first + a * WINDOW,
                      "clip_end_sample_exclusive": first + b * WINDOW})
        row["saved_windows"] += b - a
    row.update(raw_peak_abs=max(abs(lo), abs(hi)), flagged_windows=int(np.sum(~clean)), clip_count=len(paths))
    if not paths:
        row["status"] = "待复核：无连续0.5秒的无触顶区段"
    return row, paths


def prepare(manifest, output):
    entries = read_acquisition(manifest)
    check_pairs(entries)
    output.mkdir(parents=True, exist_ok=False)
    qc, tests, training = [], [], []
    calibration = defaultdict(list)
    for entry in entries:
        raw = entry.raw
        status, clips = export_record(entry, output)
        qc.append(status)
        common = {k: raw[k] for k in ("batch", "board_id", "installation_id", "label")}
        common.update(record_id=entry.id, cut_id=entry.trial_cut())
        if raw["role"] == "test":
            tests.extend({**common, **clip} for clip in clips or [{"clip_path": ""}])
        elif raw["role"] == "train":
            training.extend({**common, **clip, "pairing_mode": raw["pairing_mode"],
                             "physical_cut_id": raw["physical_cut_id"],
                             "alignment_origin_sample": math.ceil(entry.start * SAMPLE_RATE) + GUARD}
                            for clip in clips or [{"clip_path": ""}])
        else:
            calibration[raw["installation_id"]].extend({**common, **clip} for clip in clips)
    write_csv(output/"原始配对质检.csv", QC_COLUMNS, qc)
    write_csv(output/"配对盲测清单.csv", BLIND_COLUMNS, tests)
    if training:
        write_csv(output/"配对训练清单.csv", TRAIN_COLUMNS, training)
    for installation, rows in calibration.items():
        suffix = sha256(installation.encode()).hexdigest()[:8]
        write_csv(output/f"正常校准_{suffix}.csv", BLIND_COLUMNS, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    template = actions.add_parser("template", help="生成采集字段表头")
    template.add_argument("destination", type=Path)
    template.add_argument("--single", action="store_true", help="生成单传感器模板")
    intake = actions.add_parser("prepare", help="审核原始配对录音、切片并生成盲测输入")
    intake.add_argument("manifest", type=Path)
    intake.add_argument("output", type=Path)
    options = parser.parse_args()
    if options.action == "template":
        with options.destination.open("x", encoding="utf-8-sig", newline="") as stream:
            csv.writer(stream).writerow(SINGLE_FIELDS if options.single else FIELDS)
    else:
        prepare(options.manifest, options.output)


if __name__ == "__main__":
    main()
