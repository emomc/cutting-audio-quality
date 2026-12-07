"""Scope fresh reference scores to one acquisition date and cutting recipe."""

from collections import defaultdict
import math

import numpy as np

from 泛化升级 import LABELS, false_alarm_threshold
from 配对数据接入 import HARDWARE_FIELDS, PROCESS_FIELDS, capture_time


DAY_SCOPE = "day-recipe"
RECIPE_FIELDS = (*HARDWARE_FIELDS, *PROCESS_FIELDS, "gas_pressure_bar", "channel", "clip_ceiling")


def training_clock(entries):
    if not entries or not all(entry.raw.get("acquired_at") for entry in entries):
        return {}
    stamps = [capture_time(entry.raw["acquired_at"]) for entry in entries]
    return {
        "training_days": sorted({stamp.date().isoformat() for stamp in stamps}),
        "last_training_capture": max(stamps).isoformat(),
    }


def validate_forward_entries(model, entries):
    if not model.get("training_days") or not model.get("last_training_capture"):
        raise ValueError("前向验证需要训练录音的 acquired_at，请使用带采集时间的清单训练")
    last_training = capture_time(model["last_training_capture"])
    last_day = max(model["training_days"])
    for entry in entries:
        stamp = capture_time(entry.raw.get("acquired_at", ""))
        if stamp <= last_training or stamp.date().isoformat() <= last_day:
            raise ValueError(f"录音 {entry.id} 的采集日期须晚于全部训练日期")


def recipe_signature(entry):
    ceiling = "" if entry.ceiling is None else str(entry.ceiling)
    return [*(entry.raw[key] for key in RECIPE_FIELDS[:-2]), str(entry.channel), ceiling]


def day_key(installation, acquired_at, recipe_id):
    if not recipe_id:
        raise ValueError("日期校准需要控制端登记的 recipe_id")
    if not acquired_at:
        raise ValueError("日期校准需要录音的 acquired_at")
    stamp = capture_time(acquired_at)
    return (stamp.date().isoformat(), installation, recipe_id), stamp


def daily_limits(normal, defects, target, *, all_defects_covered):
    alarm = false_alarm_threshold(np.asarray(normal, dtype=float), target)
    clear = min(alarm, float(np.min(defects))) if all_defects_covered and len(defects) else None
    return alarm, clear


def daily_profiles(controls, target, mode):
    profiles = []
    for key, rows in sorted(controls.items()):
        date, installation, recipe = key
        signatures = {tuple(recipe_signature(entry)) for entry, _, _ in rows}
        if len(signatures) != 1 or not all(entry.raw["gas_pressure_bar"] for entry, _, _ in rows):
            raise ValueError(f"{date} 的工艺 {recipe} 需要一致的安装、工艺、声道和采集参数")
        valid = [(entry, value, labels) for entry, value, labels in rows if value is not None]
        if not valid:
            continue
        expected = set(valid[0][2]).difference(LABELS[:1])
        by_label = defaultdict(list)
        for entry, value, _ in valid:
            label = entry.raw["label"]
            if label not in valid[0][2]:
                raise ValueError(f"{installation} 的模型未训练校准类别 {label}")
            by_label[label].append(value)
        if not by_label[LABELS[0]]:
            continue
        defects = [value for label in expected for value in by_label[label]]
        alarm, clear = daily_limits(by_label[LABELS[0]], defects, target,
                                    all_defects_covered=all(by_label[label] for label in expected))
        profiles.append({
            "day": date, "installation_id": installation, "recipe_id": recipe,
            "threshold": alarm, "clear_below": clear, "scoring_mode": mode,
            "reference_boards": sorted({entry.raw["board_id"] for entry, _, _ in valid}),
            "reference_ids": [entry.id for entry, _, _ in valid],
            "reference_recordings": len(valid),
            "reference_count_by_label": {label: len(by_label[label]) for label in (LABELS[0], *sorted(expected))},
            "last_reference_at": max(capture_time(entry.raw["acquired_at"]) for entry, _, _ in valid).isoformat(),
            "recipe_signature": list(next(iter(signatures))),
        })
    return profiles


def index_daily_profiles(profiles):
    result = {}
    for profile in profiles:
        key, _ = day_key(profile["installation_id"], profile["last_reference_at"], profile["recipe_id"])
        if key[0] != profile["day"] or key in result:
            raise ValueError("日期校准的工艺作用域重复或不一致")
        if len(profile["recipe_signature"]) != len(RECIPE_FIELDS):
            raise ValueError("日期校准缺完整工艺和采集参数")
        lower = profile["clear_below"]
        if lower is not None and (not math.isfinite(lower) or lower > profile["threshold"]):
            raise ValueError("日期校准的正常判定阈值无效")
        result[key] = profile
    return result


def is_daily(thresholds):
    return bool(thresholds) and isinstance(next(iter(thresholds)), tuple)


def resolve_threshold(thresholds, installation, acquired_at, recipe_id, signature, *, require_daily=False):
    if not is_daily(thresholds):
        if require_daily:
            raise ValueError("跨日期旁路需要当天同工况校准")
        return thresholds.get(installation)
    key, stamp = day_key(installation, acquired_at, recipe_id)
    profile = thresholds.get(key)
    if profile is None:
        raise ValueError("该日期、安装及工艺缺少校准")
    if signature is not None and signature != profile["recipe_signature"]:
        raise ValueError("测试工艺或采集参数与日期校准不一致")
    if stamp <= capture_time(profile["last_reference_at"]):
        raise ValueError("待测录音采集时间须晚于校准样本")
    return profile
