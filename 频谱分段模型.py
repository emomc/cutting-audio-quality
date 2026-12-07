"""Fit one cut-level classifier over whole-cut and overlapping one-second spectra."""

from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.preprocessing import StandardScaler

from 泛化升级 import features


SPECTRAL_SEGMENTS = "spectral-segments"
STATIC_FEATURES = 84
L2_PENALTY = 0.08
MAX_PAIRS_PER_GROUP = 20_000


def cut_spectra(short, windows):
    whole = features(short, framewise_coarse=True)["spectral"]
    segments = [whole[:STATIC_FEATURES]]
    segments.extend(features(blocks, framewise_coarse=True)["spectral"][:STATIC_FEATURES]
                    for blocks in windows)
    return whole, np.stack(segments)


def segment_vectors(short, windows):
    return cut_spectra(short, windows)[1]


def pack_segments(vectors):
    width = max((len(row) for row in vectors if row is not None), default=0)
    x = np.zeros((len(vectors), width, STATIC_FEATURES))
    mask = np.zeros(x.shape[:-1], dtype=bool)
    for index, row in enumerate(vectors):
        if row is not None:
            x[index, :len(row)] = row
            mask[index, :len(row)] = True
    return x, mask


def ranking_pairs(labels, groups):
    rng = np.random.default_rng(0)
    pairs = []
    for group in np.unique(groups):
        rows = groups == group
        normal = np.flatnonzero(rows & (labels == 0))
        defect = np.flatnonzero(rows & (labels == 1))
        total = len(normal) * len(defect)
        if not total:
            continue
        if total <= MAX_PAIRS_PER_GROUP:
            pairs.append((np.repeat(defect, len(normal)), np.tile(normal, len(defect))))
        else:
            chosen = rng.choice(total, MAX_PAIRS_PER_GROUP, replace=False)
            pairs.append((defect[chosen // len(normal)], normal[chosen % len(normal)]))
    if not pairs:
        return None
    positive, negative = (np.concatenate(part) for part in zip(*pairs, strict=True))
    weights = np.concatenate([np.full(len(first), 1 / (len(pairs) * len(first))) for first, _ in pairs])
    return positive, negative, weights


def fit_segments(x, mask, labels, batches, *, pairing_groups=None):
    counts = Counter(zip(batches, labels, strict=True))
    weights = np.array([1 / counts[key] for key in zip(batches, labels, strict=True)])
    weights /= weights.sum()
    scaler = StandardScaler().fit(x[:, 0], sample_weight=weights)
    transformed = (x - scaler.mean_) / scaler.scale_
    flat = transformed.reshape(-1, STATIC_FEATURES)
    log_count = np.log(mask.sum(axis=1))
    pairs = ranking_pairs(labels, pairing_groups) if pairing_groups is not None else None

    def objective(params):
        slopes, offset = params[:-1], params[-1]
        logits = np.where(mask, (flat @ slopes).reshape(mask.shape), -np.inf)
        summed = logsumexp(logits, axis=1)
        cut_scores = summed - log_count + offset
        residual = weights * (expit(cut_scores) - labels)
        shares = np.exp(logits - summed[:, None])
        loss = weights @ (np.logaddexp(0, cut_scores) - labels * cut_scores)
        loss += 0.5 * L2_PENALTY * (slopes @ slopes)
        bias_gradient = residual.sum()
        if pairs is not None:
            positive, negative, pair_weights = pairs
            difference = cut_scores[positive] - cut_scores[negative]
            loss += pair_weights @ np.logaddexp(0, -difference)
            ranking_residual = -pair_weights * expit(-difference)
            residual += np.bincount(positive, weights=ranking_residual, minlength=len(labels))
            residual -= np.bincount(negative, weights=ranking_residual, minlength=len(labels))
        gradient = L2_PENALTY * slopes + (residual[:, None] * shares).ravel() @ flat
        return loss, np.r_[gradient, bias_gradient]

    fitted = minimize(objective, np.zeros(STATIC_FEATURES + 1), method="L-BFGS-B",
                      jac=True, options={"maxiter": 200 if pairs is not None else 140})
    if not fitted.success:
        raise ValueError(f"频谱分段模型训练未收敛：{fitted.message}")
    slopes = fitted.x[:-1] / scaler.scale_
    return {"slopes": slopes, "offset": fitted.x[-1] - scaler.mean_ @ slopes}


def segment_scores(model, x, mask):
    logits = np.where(mask, x @ model["slopes"], -np.inf)
    return expit(logsumexp(logits, axis=1) - np.log(mask.sum(axis=1)) + model["offset"])
