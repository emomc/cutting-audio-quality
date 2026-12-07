"""Single-channel scoring with within-condition comparisons and normal references."""

from collections import Counter

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from 泛化升级 import Configuration, HIGH_BAND_LOGISTIC, LABELS, fit, score
from 频谱分段模型 import STATIC_FEATURES, fit_segments, segment_scores


BATCH_STABLE = "batch-stable"
CROSS_DATE = "cross-date"
NORMAL_SPECTRUM = "normal-spectrum"
QUALITY_LABELS = (*LABELS, "分层", "切不透")
SHORT_WEIGHT = 0.20
MULTICLASS_CONFIG = Configuration("多缺陷频谱 Logistic", "spectral", "logistic", 0.03)
# 60–80 kHz median relative levels and local contrasts in the existing spectrum.
HIGH_BANDS = np.r_[39:49, 74:84]


def score_log_odds(values):
    return logit(np.clip(values, 1e-9, 1 - 1e-9))


def normal_reference(values):
    median, upper = np.quantile(score_log_odds(values), (0.50, 0.85))
    return float(median), float(max(upper - median, 0.25))


def fit_high_frequency(whole, labels, dates):
    counts = Counter(zip(dates, labels, strict=True))
    weights = np.array([1 / counts[key] for key in zip(dates, labels, strict=True)])
    weights /= weights.mean()
    data = whole[:, HIGH_BANDS]
    scaler = StandardScaler().fit(data, sample_weight=weights)
    classifier = LogisticRegression(C=0.03, max_iter=600)
    classifier.fit(scaler.transform(data), labels, sample_weight=weights)
    probabilities = classifier.predict_proba(scaler.transform(data[labels == 0]))[:, 1]
    return {"scaler": scaler, "classifier": classifier, "normal_reference": normal_reference(probabilities)}


def high_frequency_scores(model, whole):
    center, scale = model["normal_reference"]
    transformed = model["scaler"].transform(whole[:, HIGH_BANDS])
    log_odds = score_log_odds(model["classifier"].predict_proba(transformed)[:, 1])
    return (log_odds - center) / scale


def fit_stable(whole, segments, mask, labels, batches, conditions):
    ranked = fit_segments(segments, mask, labels, batches, pairing_groups=conditions)
    short = fit(HIGH_BAND_LOGISTIC, whole, labels, batches)
    normal = labels == 0
    return {
        "ranked": ranked,
        "short": short,
        "ranked_reference": normal_reference(segment_scores(ranked, segments[normal], mask[normal])),
        "short_reference": normal_reference(score(short, whole[normal])),
    }


def stable_scores(model, whole, segments, mask):
    ranked_center, ranked_scale = model["ranked_reference"]
    short_center, short_scale = model["short_reference"]
    ranked = (score_log_odds(segment_scores(model["ranked"], segments, mask)) - ranked_center) / ranked_scale
    short = (score_log_odds(score(model["short"], whole)) - short_center) / short_scale
    return (1 - SHORT_WEIGHT) * ranked + SHORT_WEIGHT * short


def quality_margins(defects, whole, segments, mask):
    return {
        label: stable_scores(head["model"], whole, segments, mask) - head["development_threshold"]
        for label, head in defects.items()
    }


def fit_multiclass(whole, labels, batches):
    classifier = fit(MULTICLASS_CONFIG, whole[:, :STATIC_FEATURES], labels, batches)
    probabilities = classifier.predict_proba(whole[labels == 0, :STATIC_FEATURES])
    return {"classifier": classifier, "normal_reference": normal_reference(1 - probabilities[:, 0])}


def multiclass_scores(model, whole):
    classifier = model["classifier"]
    probabilities = classifier.predict_proba(whole[:, :STATIC_FEATURES])
    center, scale = model["normal_reference"]
    risk = (score_log_odds(1 - probabilities[:, 0]) - center) / scale
    candidate = classifier.classes_[1:][np.argmax(probabilities[:, 1:], axis=1)]
    return risk, candidate, probabilities
