"""Parse completed cut events and publish complete, deduplicated sidecar results."""

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from 切割切片 import PCM_LIMIT
from 盲测统计 import REVIEW
from 配对数据接入 import capture_time


IDENTITY_FIELDS = ("batch", "board_id", "cut_id", "installation_id")
MACHINE_TIMES = ("cut_end_utc", "event_published_utc")


def audio_arguments(start, end, channel, ceiling):
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end and channel >= 0):
        raise ValueError("切割区间或声道号无效")
    if ceiling is not None and not 0 < ceiling < PCM_LIMIT:
        raise ValueError("触顶值须在 32 位有符号 PCM 的正量程内")


def read_event(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("上机事件应为 JSON 对象")
    fields = {key: str(data.get(key) or "").strip() for key in IDENTITY_FIELDS}
    if not all(fields.values()):
        raise ValueError("事件缺少批次、板号、刀号或安装编号")
    laser = data.get("laser_on")
    if laser is not None and type(laser) is not bool:
        raise ValueError("laser_on 应为布尔值")
    fields["laser_on"] = laser
    if data.get("acquired_at"):
        fields["acquired_at"] = capture_time(data["acquired_at"]).isoformat()
    if data.get("recipe_id"):
        fields["recipe_id"] = str(data["recipe_id"]).strip()
    for key in MACHINE_TIMES:
        if data.get(key):
            moment = datetime.fromisoformat(data[key])
            if moment.utcoffset() is None:
                raise ValueError(f"{key} 需要时区")
            fields[key] = moment.astimezone(timezone.utc).isoformat()
    fields["wav_path"] = str(data.get("wav_path") or "").strip()
    if laser is False:
        return fields, None
    if not fields["wav_path"]:
        raise ValueError("出光评分事件需要 WAV 路径")
    wav = (path.parent / fields["wav_path"]).resolve()
    if wav.suffix.lower() != ".wav":
        raise ValueError("事件音频路径应指向 WAV")
    start, end = float(data["stable_start_s"]), float(data["stable_end_s"])
    channel = int(str(data.get("channel", 0)))
    ceiling = data.get("clip_ceiling")
    ceiling = int(str(ceiling)) if ceiling not in (None, "") else None
    audio_arguments(start, end, channel, ceiling)
    fields.update(stable_start_s=start, stable_end_s=end, channel=channel, clip_ceiling=ceiling)
    if laser is True:
        start_signal = data.get("laser_on_start_s")
        end_signal = data.get("laser_on_end_s")
        if start_signal is not None and end_signal is not None:
            start_signal, end_signal = float(start_signal), float(end_signal)
            audio_arguments(start_signal, end_signal, channel, ceiling)
            fields.update(laser_on_start_s=start_signal, laser_on_end_s=end_signal)
    return fields, wav


def phase_rejection(fields, require_cut_signal):
    laser = fields["laser_on"]
    if laser is False:
        return {"status": "非切割", "prediction": REVIEW, "score": None, "reason": "机床确认无实际出光"}
    if laser is None and require_cut_signal:
        reason = "缺少机床实际出光状态"
    elif laser is True and "laser_on_start_s" not in fields:
        reason = "缺少 WAV 时间轴上的实际出光起止时间"
    elif laser is True and not (fields["laser_on_start_s"] <= fields["stable_start_s"]
                                and fields["stable_end_s"] <= fields["laser_on_end_s"]):
        reason = "稳定切割区间超出实际出光区间"
    else:
        return None
    return {"status": REVIEW, "prediction": REVIEW, "score": None, "reason": reason}


def event_delays(fields):
    completed = datetime.now(timezone.utc)
    timing = {"result_at_utc": completed.isoformat()}
    for source, metric in zip(MACHINE_TIMES, ("cut_to_result_ms", "event_to_result_ms"), strict=True):
        if source in fields:
            duration = (completed - datetime.fromisoformat(fields[source])).total_seconds() * 1000
            timing[metric] = round(duration, 3) if duration >= 0 else None
    return timing


def atomic_result(path, row):
    handle = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False)
    staging = Path(handle.name)
    try:
        with handle:
            json.dump(row, handle, ensure_ascii=False, indent=2, allow_nan=False)
        try:
            if os.name == "nt":
                staging.rename(path)
            else:
                os.link(staging, path)
        except FileExistsError:
            return False
        return True
    finally:
        staging.unlink(missing_ok=True)
