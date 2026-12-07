"""Audit whether the recorded process settings separate the slag labels."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from 切割切片 import write_csv
from 泛化模型 import read_rows
from 泛化升级 import Configuration, LABELS, fit, held_out_scores, record_point, score, select_threshold
from 旧高度复核 import runs


LOG_FIELDS = ("TimeMs", "焦点位置", "切割气体气压", "X轴反馈速度", "Y轴反馈速度")
AVAILABLE = "有稳定气压和焦点读数"


def stable_settings(archive, source):
    member = source["machine_log_member"]
    if not member:
        return {}, "无机床日志"
    with archive.open(member) as handle:
        header = handle.readline().decode("utf-8-sig").strip().split(",")
        if not set(LOG_FIELDS).issubset(header):
            return {}, "缺少工艺字段"
        columns = [header.index(field) for field in LOG_FIELDS]
        data = np.loadtxt(handle, encoding="utf-8", delimiter=",", usecols=columns, ndmin=2)
    time, focus, pressure, vx, vy = data.T
    if not len(time) or not np.isfinite(data).all() or np.any(np.diff(time) < 0):
        return {}, "时间序列无效"
    low, high = np.percentile(pressure, [10, 90])
    if high - low < 1:
        return {}, "缺少可区分的气压平台"
    start, end = (float(source[k]) for k in ("core_start_s", "core_end_s"))
    center = 500 * (start + end)
    radius = min(600.0, 250 * (end - start))
    selected = (np.abs(time - center) <= radius) & (pressure > low + 0.65 * (high - low))
    selected &= pressure >= 0.8 * high
    segments = [(a, b) for a, b in runs(selected) if time[b - 1] - time[a] >= 200]
    if len(segments) != 1:
        return {}, "切割段附近无唯一稳定气压平台"
    a, b = segments[0]
    if np.ptp(np.percentile(focus[a:b], [10, 90])) > 0.5:
        return {}, "焦点读数不稳定"
    speed = np.hypot(vx[a:b], vy[a:b])
    return {
        "log_start_s": time[a] / 1000, "log_end_s": time[b - 1] / 1000,
        "focus_median": np.median(focus[a:b]), "pressure_median": np.median(pressure[a:b]),
        "speed_median": np.median(speed) if np.mean(speed >= 500_000) >= 0.8 else "",
    }, AVAILABLE


def settings_table(project, archive_path):
    rows = [row for row in read_rows(project / "原始录音质检.csv") if row["label"] in LABELS and row["core_windows"]]
    result = []
    with ZipFile(archive_path, metadata_encoding="gbk") as archive:
        for row in rows:
            settings, status = stable_settings(archive, row)
            result.append({
                **{key: row[key] for key in ("record_id", "batch", "label", "wav_member", "machine_log_member")},
                "status": status, "log_start_s": "", "log_end_s": "", "focus_median": "", "pressure_median": "",
                "speed_median": "", **settings,
            })
    return result


def matching(rows):
    summary = []
    for batch in sorted({row["batch"] for row in rows}):
        cohort = [row for row in rows if row["batch"] == batch]
        normal, slag = ([row for row in cohort if row["status"] == AVAILABLE and row["label"] == lbl] for lbl in LABELS)
        if not normal or not slag:
            continue
        differences = []
        for key in ("focus_median", "pressure_median", "speed_median"):
            left = np.array([row[key] if row[key] != "" else np.nan for row in normal])
            right = np.array([row[key] if row[key] != "" else np.nan for row in slag])
            delta = np.abs(left[:, None] - right)
            if key == "speed_median":
                delta /= np.maximum(left[:, None], right)
            differences.append(delta)
        focus, pressure, speed = differences
        for f, p, v in ((0.20, 0.35, 0.02), (0.40, 0.60, 0.05)):
            by_settings = (focus <= f) & (pressure <= p)
            feasible = by_settings & (speed <= v)
            summary.append({
                "batch": batch, "source_normal": sum(r["label"] == LABELS[0] for r in cohort),
                "source_slag": sum(r["label"] == LABELS[1] for r in cohort),
                "logged_normal": len(normal), "logged_slag": len(slag),
                "speed_normal": sum(r["speed_median"] != "" for r in normal),
                "speed_slag": sum(r["speed_median"] != "" for r in slag),
                "normal_focus_min": min(r["focus_median"] for r in normal),
                "normal_focus_max": max(r["focus_median"] for r in normal),
                "slag_focus_min": min(r["focus_median"] for r in slag),
                "slag_focus_max": max(r["focus_median"] for r in slag),
                "min_focus_difference": float(focus.min()),
                "focus_tolerance": f, "pressure_tolerance": p, "relative_speed_tolerance": v,
                "focus_pressure_pairs": pair_count(by_settings), "focus_pressure_speed_pairs": pair_count(feasible),
            })
    return summary


def pair_count(allowed):
    selected = maximum_bipartite_matching(csr_matrix(allowed), perm_type="column")
    return int((selected >= 0).sum())


def compare(project, rows):
    archive = project / "泛化高频分支结果/升级特征矩阵.npz"
    with np.load(archive, allow_pickle=False) as saved:
        audio = dict(zip(saved["records"], saved["spectral"], strict=True))
    common = [row for row in rows if row["status"] == AVAILABLE and row["record_id"] in audio]
    ids = np.array([row["record_id"] for row in common])
    dates = np.array([row["batch"] for row in common])
    y = np.array([LABELS.index(row["label"]) for row in common])
    acoustics = np.stack([audio[ident] for ident in ids])
    process = np.array([[row["focus_median"], row["pressure_median"]] for row in common])
    methods = (("仅焦点", process[:, :1]), ("仅焦点及气压", process),
               ("仅音频", acoustics), ("音频及工艺", np.column_stack((acoustics, process))))
    output = []
    for name, x in methods:
        config = Configuration(name, "spectral", "logistic", 0.03)
        for date in np.unique(dates):
            test = dates == date
            model = fit(config, x[~test], y[~test], dates[~test])
            threshold = select_threshold(held_out_scores(config, x[~test], y[~test], dates[~test]), 0.15)
            row, _ = record_point(name, date, "训练集留批阈值", threshold, y[test],
                                  score(model, x[test]), ids[test], int((~test).sum()), 0.15)
            output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("project", "archive", "output"):
        parser.add_argument(key, type=Path)
    options = parser.parse_args()
    details = settings_table(options.project, options.archive)
    paired = matching(details)
    models = compare(options.project, details)
    options.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("工艺读数逐刀核查.csv", details), ("同工况样本覆盖.csv", paired),
                       ("音频和工艺留批对照.csv", models)):
        write_csv(options.output / name, tuple(rows[0]), rows)
    print(f"有稳定工艺读数 {sum(r['status'] == AVAILABLE for r in details)}/{len(details)} 条")


if __name__ == "__main__":
    main()
