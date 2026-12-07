"""Exercise training, independent calibration, blind replay and guarded single-channel events."""

import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

import numpy as np

from 切割切片 import SAMPLE_RATE
from 切割质量模型 import BATCH_STABLE, CROSS_DATE, NORMAL_SPECTRUM, QUALITY_LABELS
from 泛化模型 import read_rows
from 配对数据接入 import SINGLE_FIELDS


BANDS = ((18_000, 36_000, 63_000), (23_000, 47_000, 73_000),
         (15_000, 53_000, 67_000), (27_000, 43_000, 77_000))


def write_wav(path, label, seed, quiet=False):
    t = np.arange(int(SAMPLE_RATE * 2.35)) / SAMPLE_RATE
    rng = np.random.default_rng(seed)
    active = sum(np.sin(2 * np.pi * hz * t + phase)
                 for hz, phase in zip(BANDS[QUALITY_LABELS.index(label)], (0.1, 1.1, 1.7), strict=True))
    samples = (active * (1 + 0.12 * np.sin(2 * np.pi * (13 + seed) * t))
               + 0.12 * rng.standard_normal(t.size)) * 60_000_000
    pcm = np.zeros(t.size, "<i4") if quiet else samples.astype("<i4")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 4, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())


def fixture(root):
    batch_roles = (("train-a", "train"), ("train-b", "train"), ("blind", "test"))
    cases = [(b, role, label, False) for b, role in batch_roles for label in QUALITY_LABELS]
    cases += [("calibration", "calibration", "正常", False)] * 4
    cases.append(("blind", "test", "挂渣", True))
    rows, wav_by_label = [], {}
    for seed, (batch, role, label, quiet) in enumerate(cases, 1):
        wav = root / f"单声道-{seed}.wav"
        write_wav(wav, label, seed, quiet)
        if role == "test" and not quiet:
            wav_by_label[label] = wav
        rows.append({
            "role": role, "batch": batch, "board_id": f"board-{seed}", "cut_id": "01",
            "installation_id": "位置A", "label": label, "wav_path": wav.name,
            "stable_start_s": 0.05, "stable_end_s": 2.30,
            "distance_mm": 100, "angle_deg": 0, "sensor_model": "fixture-microphone", "gain_db": 0,
            "head_id": "fixture-head", "material": "碳钢", "thickness_mm": 16, "power_kw": 20,
            "gas": "空气", "speed_m_min": 3, "focus_mm": -5, "gas_pressure_bar": 6.5,
        })
    manifest = root / "合成采集清单.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, SINGLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return manifest, wav_by_label


def verify():
    program = Path(__file__).resolve().with_name("单传感器流程.py")

    def run(*args, capture=False):
        return subprocess.run([sys.executable, "-X", "utf8", str(program), *map(str, args)],
                              check=True, capture_output=capture, encoding="utf-8")

    with TemporaryDirectory(prefix="laser-comprehensive-selftest-") as temporary:
        root = Path(temporary)
        manifest, wav = fixture(root)
        trained = root / "训练"
        train_args = ("--defect", "挂渣", "--defect", "分层", "--defect", "切不透")
        run("train", manifest, trained, "--algorithm", BATCH_STABLE, *train_args)
        model = trained / "同工况分安装综合.joblib"
        calibration = root / "现场阈值.json"
        run("calibrate", model, manifest, calibration)
        validation = root / "盲测"
        required_args = ("--required-defect", "挂渣", "--required-defect", "分层", "--required-defect", "切不透")
        run("blind", model, manifest, validation, "--calibration", calibration, *required_args)
        detail = read_rows(validation / "盲测逐刀.csv")
        comparison = read_rows(validation / "盲测逐类.csv")
        total = next(row for row in read_rows(validation / "盲测汇总.csv")
                     if row["batch"] == "全部批次" and row["scope"] == "全部录音")
        scored = [row for row in detail if row["eligible"] == "1"]
        correct = sum(row["prediction"] == row["label"] for row in scored)
        assert len(detail) == 5 and len(scored) == 4
        assert all(row["scoring_mode"] == BATCH_STABLE and row["threshold_source"] == "现场校准"
                   and row["label_supported"] == "1" for row in scored)
        assert float(total["accuracy_among_scored"]) == correct / 4
        assert float(total["correct_of_all_cuts"]) == correct / 5
        assert total["required_coverage_complete"] == "1"
        assert int(total["accuracy_and_required_coverage_reach_target"]) == int(correct / 5 >= 0.80)
        assert {r["label"] for r in comparison if r["batch"] == "全部批次"} == set(QUALITY_LABELS)
        assert correct >= 3, [(row["label"], row["prediction"]) for row in detail]

        probe = json.loads(run("predict", model, wav["正常"], "--start", ".05", "--end", "2.30",
                               "--installation", "位置A", "--calibration", calibration, capture=True).stdout)
        assert probe["score"] is not None and set(probe["supported_labels"]) == set(QUALITY_LABELS)
        event = {"batch": "watch-demo", "board_id": "watch-board", "installation_id": "位置A",
                 "wav_path": wav["正常"].name, "stable_start_s": 0.05, "stable_end_s": 2.30}
        now = datetime.now(timezone.utc)
        active = {"laser_on": True, "laser_on_start_s": 0.04, "laser_on_end_s": 2.31,
                  "cut_end_utc": (now - timedelta(milliseconds=100)).isoformat(),
                  "event_published_utc": now.isoformat()}
        cases = {
            "active": active,
            "no-light": {"laser_on": False, "wav_path": ""},
            "unknown": {},
            "outside": {**active, "laser_on_start_s": 0.50},
            "waiting": {**active, "wav_path": "等待音频.wav"},
        }
        for cut, fields in cases.items():
            path = root / f"{cut}.ready.json"
            path.write_text(json.dumps({**event, **fields, "cut_id": cut}, ensure_ascii=False), encoding="utf-8")
        (root / "未发布.tmp").write_text("{}", encoding="utf-8")
        output = root / "旁路输出"

        def watch_once():
            run("watch", model, root, output, "--once", "--calibration", calibration,
                "--required-defect", "分层", "--required-defect", "切不透")
            return {row["cut_id"]: row for path in output.glob("*.json")
                    if (row := json.loads(path.read_text(encoding="utf-8")))}

        initial = watch_once()
        assert set(initial) == {"active", "no-light", "unknown", "outside"}
        assert initial["active"]["score"] == probe["score"]
        assert initial["active"]["cut_to_result_ms"] >= initial["active"]["event_to_result_ms"] >= 0
        assert initial["no-light"]["status"] == "非切割"
        assert all(initial[key]["score"] is None for key in ("no-light", "unknown", "outside"))
        copyfile(wav["正常"], root / "等待音频.wav")
        final = watch_once()
        assert final["waiting"]["score"] == probe["score"]
        assert watch_once() == final
    print("单声道综合自检通过。多缺陷训练、独立校准、逐类盲测、出光拦截和旁路重试已验证。")


def verify_dates():
    from 单传感器流程 import adapt_day, blind, load_scoring, score_entry
    from 配对数据接入 import read_acquisition

    program = Path(__file__).resolve().with_name("单传感器流程.py")
    with TemporaryDirectory(prefix="laser-date-selftest-") as temporary:
        root = Path(temporary)
        original, _ = fixture(root)
        rows = [r for r in read_rows(original) if r["label"] in ("正常", "挂渣")]
        days = {"train-a": "2026-11-01", "train-b": "2026-11-02",
                "calibration": "2026-11-03", "blind": "2026-11-03"}
        for index, row in enumerate(rows):
            day = days[row["batch"]]
            hour = "10" if row["role"] == "test" else "09"
            row.update(acquired_at=f"{day}T{hour}:{index:02d}:00+08:00", recipe_id="16mm空气")
            if row["role"] == "calibration":
                row["role"] = "adaptation"
        normal = next(r for r in rows if r["role"] == "adaptation")
        write_wav(root / "日期校准挂渣.wav", "挂渣", 44)
        rows.append({**normal, "board_id": "日期校准挂渣板", "wav_path": "日期校准挂渣.wav", "label": "挂渣"})

        def manifest(name, content):
            target = root / name
            with target.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, SINGLE_FIELDS)
                writer.writeheader()
                writer.writerows(content)
            return target

        def run(*args):
            subprocess.run([sys.executable, "-X", "utf8", str(program), *map(str, args)], check=True)

        source = manifest("按日采集.csv", rows)
        trained = root / "按日训练"
        run("train", source, trained, "--algorithm", CROSS_DATE)
        model_path = trained / "同工况共享跨日期.joblib"
        profile = root / "当天阈值.json"
        run("adapt", model_path, source, profile)
        tested = root / "前向盲测"
        run("blind", model_path, source, tested, "--calibration", profile, "--forward", "--required-defect", "挂渣",
            "--zero-miss")
        check = read_rows(tested / "按日期汇总.csv")
        assert {r["acquisition_date"] for r in check} == {"2026-11-03", "全部日期"}
        cuts = read_rows(tested / "盲测逐刀.csv")
        assert len(cuts) == 3 and sum(r["audio_scored"] == "1" for r in cuts) == 2
        assert all(r["calibration_day"] == "2026-11-03" for r in cuts)
        full = next(r for r in check if r["acquisition_date"] == "全部日期" and r["scope"] == "全部录音")
        assert full["zero_miss_verified"] == "0" and int(full["required_defects_not_auto_detected"]) >= 1
        model, config, _, _ = load_scoring(model_path, profile)
        assert model["training_days"] == ["2026-11-01", "2026-11-02"]
        gates = next(iter(config.values()))
        assert gates["clear_below"] <= gates["threshold"]

        invalid = [{**row, "acquired_at": row["acquired_at"].replace("11-03T10", "11-02T10")}
                   if row["role"] == "test" else row for row in rows]
        try:
            blind(manifest("错误日期.csv", invalid), model_path, root / "泄漏检查", profile, forward=True)
        except ValueError as error:
            assert "晚于全部训练日期" in str(error)
        else:
            raise AssertionError("前向盲测接纳了训练日期内的录音")

        normals_only = [r for r in rows if not (r["role"] == "adaptation" and r["label"] == "挂渣")]
        partial = root / "仅正常参照.json"
        adapt_day(manifest("仅正常参照.csv", normals_only), model_path, partial)
        _, limited, *_ = load_scoring(model_path, partial)
        assert next(iter(limited.values()))["clear_below"] is None
        example = next(r for r in read_acquisition(source, allow_adaptation=True)
                       if r.raw["role"] == "test" and r.raw["label"] == "正常")
        assert score_entry(model, limited, example)["prediction"] != "正常"

        inbox = root / "事件"
        inbox.mkdir()
        active = {"batch": "新日旁路", "board_id": "新日板", "installation_id": "位置A", "laser_on": True,
                  "laser_on_start_s": 0.02, "laser_on_end_s": 2.32, "stable_start_s": 0.05,
                  "stable_end_s": 2.30, "wav_path": str(example.path), "recipe_id": "16mm空气",
                  "acquired_at": "2026-11-03T11:00:00+08:00"}
        cases = {"当天": {}, "次日": {"acquired_at": "2026-11-04T11:00:00+08:00"},
                 "越时": {"acquired_at": "2026-11-03T08:00:00+08:00"},
                 "错配": {"recipe_id": "另一个工艺"}, "无出光": {"laser_on": False}}
        for cut, fields in cases.items():
            (inbox / f"{cut}.ready.json").write_text(
                json.dumps({**active, **fields, "cut_id": cut}, ensure_ascii=False), encoding="utf-8")
        result = root / "日期旁路结果"
        run("watch", model_path, inbox, result, "--calibration", profile, "--once")
        found = {}
        for path in result.glob("*.json"):
            value = json.loads(path.read_text(encoding="utf-8"))
            found[value["cut_id"]] = value
        assert found["当天"]["score"] is not None and found["当天"]["calibration_day"] == "2026-11-03"
        assert all(found[k]["prediction"] == "待复核" and found[k]["score"] is None
                   for k in ("次日", "越时", "错配"))
        assert found["无出光"]["status"] == "非切割"
    print("跨日期自检通过。前向独立、双阈值、工艺匹配和出光拦截已验证。")


def verify_normal_spectrum():
    from scipy.signal import butter, sosfilt
    from 单传感器流程 import blind, load_scoring, score_entry
    from 配对数据接入 import read_acquisition

    program = Path(__file__).resolve().with_name("单传感器流程.py")
    with TemporaryDirectory(prefix="laser-spectrum-selftest-") as temporary:
        root = Path(temporary)
        original, _ = fixture(root)
        fields = read_rows(original)[0]
        bands = {"正常": (62_000, 68_000), "挂渣": (72_000, 78_000)}
        filters = {label: butter(4, limits, btype="bandpass", fs=SAMPLE_RATE, output="sos")
                   for label, limits in bands.items()}

        def write_spectrum(wav, label, seed):
            noise = np.random.default_rng(seed).standard_normal(int(2.35 * SAMPLE_RATE))
            acoustic = 0.25 * noise + 3 * sosfilt(filters[label], noise)
            with wave.open(str(wav), "wb") as stream:
                stream.setparams((1, 4, SAMPLE_RATE, 0, "NONE", "not compressed"))
                stream.writeframes((60_000_000 * acoustic).astype("<i4").tobytes())

        def save_manifest(name, content):
            path = root / name
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, SINGLE_FIELDS)
                writer.writeheader()
                writer.writerows(content)
            return path

        rows = []
        for day in range(1, 5):
            reference_role, cut_role = ("adaptation", "test") if day == 4 else ("calibration", "train")
            roles = ((reference_role, "正常"), (reference_role, "正常"),
                     (cut_role, "正常"), (cut_role, "挂渣"))
            for minute, (role, label) in enumerate(roles, 1):
                seed = day * 10 + minute
                wav = root / f"频谱-{seed}.wav"
                write_spectrum(wav, label, seed)
                rows.append({**fields, "wav_path": wav.name, "label": label, "role": role,
                             "batch": f"频谱-{day}", "board_id": f"频谱板-{seed}",
                             "recipe_id": "16mm空气", "acquired_at": f"2026-11-{day:02}T09:{minute:02}:00+08:00"})
        manifest = save_manifest("正常频谱采集.csv", rows)

        def run(*args):
            subprocess.run([sys.executable, "-X", "utf8", str(program), *map(str, args)], check=True)

        trained, profile, trials = (root / name for name in ("训练", "当天频谱.json", "盲测"))
        model_path = trained / "正常频谱校准.joblib"
        run("train", manifest, trained, "--algorithm", NORMAL_SPECTRUM)
        run("adapt", model_path, manifest, profile)
        run("blind", model_path, manifest, trials, "--calibration", profile, "--forward", "--zero-miss")
        cuts = read_rows(trials / "盲测逐刀.csv")
        assert len(cuts) == 2 and all(cut["audio_scored"] == "1" for cut in cuts)
        normal, slag = cuts
        assert float(normal["score"]) < float(slag["score"]) and slag["prediction"] == "挂渣"
        accepted = json.loads((trials / "联合验收.json").read_text(encoding="utf-8"))
        assert accepted["联合验收"] == "通过" and all(accepted["核验条件"].values())

        false_alarm_wav = root / "误报用录音.wav"
        write_spectrum(false_alarm_wav, "挂渣", 45)
        mistaken = {**rows[-2], "wav_path": false_alarm_wav.name, "board_id": "频谱板-45"}
        low_accuracy = root / "有误报的盲测"
        blind(save_manifest("误报清单.csv", [*rows, mistaken]), model_path, low_accuracy, profile,
              forward=True, zero_miss=True)
        verdict = json.loads((low_accuracy / "联合验收.json").read_text(encoding="utf-8"))
        assert verdict["联合验收"] == "未通过" and verdict["目标缺陷未检出"] == 0
        assert not verdict["核验条件"]["全部录音准确率达标"]

        copied = root / "另名录音.wav"
        prior = next(row for row in rows if row["role"] == "train" and row["label"] == "正常")
        copyfile(root / prior["wav_path"], copied)
        copied_rows = [*rows[:-2], {**rows[-2], "wav_path": copied.name}, rows[-1]]
        try:
            blind(save_manifest("重复录音.csv", copied_rows), model_path, root / "复制检查", profile,
                  forward=True, zero_miss=True)
        except ValueError as error:
            assert "相同 WAV 内容" in str(error)
        else:
            raise AssertionError("另名的训练录音被用于盲测")

        model, profiles, *_ = load_scoring(model_path, profile)
        reference = next(iter(profiles.values()))
        assert reference["reference_boards"] == ["频谱板-41", "频谱板-42"]
        assert len(reference["normal_spectrum"]) == 100
        example = next(e for e in read_acquisition(manifest, allow_adaptation=True) if e.raw["role"] == "test")
        assert score_entry(model, {}, example)["prediction"] == "待复核"

        inbox = root / "事件"
        inbox.mkdir()
        active = {"batch": "频谱旁路", "board_id": "新板", "installation_id": "位置A", "laser_on": True,
                  "laser_on_start_s": 0.02, "laser_on_end_s": 2.32, "stable_start_s": 0.05,
                  "stable_end_s": 2.30, "wav_path": str(example.path), "recipe_id": "16mm空气",
                  "acquired_at": "2026-11-04T10:00:00+08:00"}
        cases = {"当天": {}, "早于参照": {"acquired_at": "2026-11-04T09:01:00+08:00"},
                 "错工艺": {"recipe_id": "不匹配"}, "无出光": {"laser_on": False}}
        for cut, changes in cases.items():
            event = {**active, **changes, "cut_id": cut}
            (inbox / f"{cut}.ready.json").write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")
        results = root / "频谱旁路结果"
        run("watch", model_path, inbox, results, "--calibration", profile, "--once")
        values = [json.loads(path.read_text(encoding="utf-8")) for path in results.glob("*.json")]
        by_cut = {value["cut_id"]: value for value in values}
        assert by_cut["当天"]["score"] is not None
        assert all(by_cut[name]["prediction"] == "待复核" for name in ("早于参照", "错工艺"))
        assert by_cut["无出光"]["status"] == "非切割"
    print("正常频谱校准自检通过。正常参照、前向盲测和机床旁路已验证。")


if __name__ == "__main__":
    verify()
    verify_dates()
    verify_normal_spectrum()
