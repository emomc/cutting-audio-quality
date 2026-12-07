"""Render the 1020 review sheet with time markers from the candidate manifest."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from 切割切片 import SAMPLE_RATE
from 旧高度复核 import LEGACY_CEILING, read_pcm


def draw(raw, manifest, destination):
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    by_file = defaultdict(list)
    for row in rows:
        by_file[row["wav"]].append(row)
    series = sorted(by_file.values(), key=lambda r: (
        r[0]["board_from_filename"], r[0]["height_from_filename"] != "档名未标高度", r[0]["wav"]
    ))
    font_path = next(p for p in (
        Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/simhei.ttf")
    ) if p.is_file())
    fontManager.addfont(str(font_path))
    font = FontProperties(fname=font_path)
    plt.rcParams.update({
        "font.family": font.get_name(), "axes.unicode_minus": False,
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#263944", "xtick.color": "#354752", "ytick.color": "#354752",
    })
    fig, axes = plt.subplots(len(series), 1, figsize=(14, 10.5), sharex=True,
                             gridspec_kw={"hspace": 0.71})
    fig.subplots_adjust(left=0.10, right=0.95, top=0.825, bottom=0.085)
    fig.text(.10, .948, "10 月 20 日  A、B 板切割录音复核", fontsize=25,
             weight="bold", color="#122b36")
    fig.text(.10, .911, "音频从 WAV 起点计秒。灰色区间使用机床日志的原始时间。",
             fontsize=12.5, color="#405763")
    legend = [
        Line2D([], [], color="#315775", lw=1.5, label="声道 0 电平"),
        Patch(facecolor="#dce3e9", label="机床运动区间"),
        Patch(facecolor="#98d7c4", label="候选切割段"),
        Line2D([], [], color="#c55c26", marker="|", markersize=9, lw=0, label="检测到触顶"),
    ]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.096,.888),
               frameon=False, ncol=4, columnspacing=2.3)
    frame = SAMPLE_RATE // 50
    duration = 0.0
    for axis, group in zip(axes, series, strict=True):
        title = group[0]["wav"]
        audio = read_pcm((raw / title).read_bytes())[:, 0]
        blocks = audio[:len(audio)//frame*frame].reshape(-1, frame)
        times = (np.arange(len(blocks)) + 0.5) * frame / SAMPLE_RATE
        duration = max(duration, len(audio) / SAMPLE_RATE)
        rms = 10 * np.log10(np.maximum(np.mean((blocks.astype(float)/2**31)**2, axis=1), 1e-20))
        ceiling = ((blocks >= LEGACY_CEILING) | (blocks <= -LEGACY_CEILING)).any(axis=1)
        for a, b in {(r["machine_start_s"], r["machine_end_s"]) for r in group if r["machine_start_s"]}:
            axis.axvspan(float(a), float(b), color="#dce3e9", linewidth=0, zorder=0)
        for r in group:
            if not r["clip_path"]:
                continue
            a, b = (float(r[key]) for key in ("clip_start_s", "clip_end_s"))
            axis.axvspan(a, b, facecolor="#98d7c4", linewidth=0, zorder=1)
            axis.text((a+b)/2, -7.0, f"{a:.2f}–{b:.2f}", fontsize=9,
                      ha="center", va="bottom", color="#0e634c", zorder=4)
        axis.plot(times, rms, color="#315775", lw=0.9, zorder=2)
        axis.scatter(times[ceiling], np.full(np.sum(ceiling), -61),
                     marker="|", color="#c55c26", s=24, alpha=.72, zorder=3)
        axis.set_ylim(-66, 2)
        axis.set_yticks([-60, -40, -20, 0])
        axis.grid(axis="y", color="#e7edef", linewidth=.6)
        axis.set_title(title, loc="left", fontsize=12, pad=6, color="#173443", weight="bold")
        axis.tick_params(axis="x", labelbottom=True, pad=1, length=3)
    axes[-1].set_xlim(0, int(np.ceil(duration / 5)) * 5)
    axes[-1].set_xlabel("原始录音时间（秒）", labelpad=5)
    fig.supylabel("RMS（dBFS）", x=.037, color="#405763")
    fig.text(.10, .024, "请结合现场记录确认安装高度、青色候选段的逐刀时间和实物质检标签。",
             fontsize=10, color="#405763")
    fig.savefig(destination, dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "manifest", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    draw(args.raw, args.manifest, args.destination)
