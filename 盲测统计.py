"""Report both scored accuracy and total registered cuts, including pending review."""

from collections import Counter, defaultdict

import numpy as np

from 泛化升级 import LABELS
from 切割质量模型 import QUALITY_LABELS


REVIEW = "待复核"


def summarize_trials(rows, accuracy_target, model_hash, calibration_hash, *, required_defects=(), zero_miss=False):
    batches = defaultdict(list)
    for row in rows:
        batches[row["batch"], row["installation_id"]].append(row)
    cohorts = [*sorted(batches.items()), (("全部批次", "全部安装"), rows)]
    summary, confusion = [], []
    paired_scope = ("同工况两类均有效" if all(row["label"] in LABELS for row in rows)
                    else "同工况正常与缺陷均有效")
    requested = tuple(dict.fromkeys(required_defects or (LABELS[1:] if zero_miss else ())))
    required = (LABELS[0], *requested) if requested else ()
    for (batch, installation), cuts in cohorts:
        for scope, selected in (("全部录音", cuts),
                                (paired_scope, [r for r in cuts if r["recorded_process_pair_scored"]])):
            meta = {"batch": batch, "installation_id": installation, "scope": scope}
            eligible = [row for row in selected if row["eligible"]]
            matrix = Counter((row["label"], row["prediction"]) for row in eligible)
            actual = Counter(row["label"] for row in selected)
            scored = Counter(row["label"] for row in eligible)
            normal, slag = LABELS
            false_alarms = sum(matrix[normal, label] for label in QUALITY_LABELS[1:])
            missed_slag = matrix[slag, normal]
            defect_misses = sum(matrix[label, normal] for label in QUALITY_LABELS[1:])
            correct = sum(matrix[label, label] for label in QUALITY_LABELS)
            accuracy = correct / len(eligible) if eligible else None
            correct_of_source = correct / len(selected) if selected else None
            defect_scored = len(eligible) - scored[normal]
            audio_scored = sum(row.get("audio_scored", row["eligible"]) for row in selected)
            missing = [label for label in required if not scored[label]]
            unsupported = [label for label in required
                           if any(label not in row["supported_labels"] for row in selected)]
            class_coverage_complete = bool(selected and not (missing or unsupported))
            required_misses = sum(actual[label] - matrix[label, label] for label in requested)
            zero_miss_verified = class_coverage_complete and required_misses == 0
            summary.append({
                **meta, "source_cuts": len(selected), "boards": len({row["board_id"] for row in selected}),
                "coverage": len(eligible) / len(selected) if selected else "",
                "audio_score_coverage": audio_scored / len(selected) if selected else "",
                "scored_cuts_for_review": audio_scored - len(eligible),
                "correct_cuts": correct, "accuracy_among_scored": accuracy,
                "correct_of_all_cuts": correct_of_source, "accuracy_target": accuracy_target,
                "scored_accuracy_reaches_target": int(accuracy >= accuracy_target) if accuracy is not None else "",
                "correct_of_all_reaches_target": int(correct_of_source >= accuracy_target)
                if correct_of_source is not None else "",
                "scored_normal": scored[normal], "scored_slag": scored[slag],
                "normal_for_review": actual[normal] - scored[normal], "slag_for_review": actual[slag] - scored[slag],
                "false_alarms": false_alarms, "missed_slag": missed_slag,
                "false_alarm_rate": false_alarms / scored[normal] if scored[normal] else "",
                "false_alarm_rate_of_source": false_alarms / actual[normal] if actual[normal] else "",
                "slag_miss_rate": missed_slag / scored[slag] if scored[slag] else "",
                "slag_detected_of_source": matrix[slag, slag] / actual[slag] if actual[slag] else "",
                "slag_not_auto_detected": actual[slag] - matrix[slag, slag],
                "defect_missed_as_normal": defect_misses,
                "defect_miss_rate": defect_misses / defect_scored if defect_scored else "",
                "defects_cleared_as_normal_of_source":
                defect_misses / (len(selected) - actual[normal]) if len(selected) > actual[normal] else "",
                "defect_type_errors": sum(matrix[label, predicted] for label in QUALITY_LABELS[1:]
                                          for predicted in QUALITY_LABELS[1:] if predicted != label),
                "defects_for_review": len(selected) - actual[normal] - defect_scored,
                "unsupported_label_cuts": sum(not row["label_supported"] for row in selected),
                "required_labels": "、".join(required),
                "required_labels_without_scored_examples": "、".join(missing),
                "required_labels_unsupported_by_model": "、".join(unsupported),
                "required_coverage_complete": int(class_coverage_complete) if required else "",
                "required_defects_not_auto_detected": required_misses if requested else "",
                "zero_miss_verified": int(zero_miss_verified) if zero_miss else "",
                "accuracy_coverage_and_zero_miss_reach_target":
                int(zero_miss_verified and correct_of_source >= accuracy_target)
                if zero_miss and correct_of_source is not None else "",
                "accuracy_and_required_coverage_reach_target":
                int(class_coverage_complete and correct_of_source >= accuracy_target)
                if required and correct_of_source is not None else "",
                "processing_ms_p95": float(np.percentile([row["processing_ms"] for row in selected], 95))
                if selected else "",
                "model_sha256": model_hash, "calibration_sha256": calibration_hash,
            })
            for label in QUALITY_LABELS:
                if not actual[label]:
                    continue
                confusion.append({
                    **meta, "label": label, "source_cuts": actual[label], "scored_cuts": scored[label],
                    **{f"预测_{predicted}": matrix[label, predicted] for predicted in QUALITY_LABELS},
                    f"预测_{REVIEW}": actual[label] - scored[label],
                    "recall_of_scored": matrix[label, label] / scored[label] if scored[label] else "",
                    "recall_of_all": matrix[label, label] / actual[label],
                })
    return summary, confusion
