"""Summarize low-frequency modulation of acoustic bands within stable cutting intervals."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from 泛化升级 import FRAME, TAPER
from 通道校准 import paired_blocks, read_quality


ENVELOPE_RATE = 50
MIN_ENVELOPE_FFT = 256
MODULATION_BANDS = ((0.8, 5), (5, 12), (12, 24))
LAGS = (3, 8, 15)


def envelope(samples):
    frames = samples.astype(np.float64).reshape(-1, FRAME) / 2**31
    frames -= frames.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(frames * TAPER, axis=1))**2
    acoustic_bands = power[:, 200:1600].reshape(len(power), 7, 200).sum(axis=2)
    bands = 10*np.log10(np.maximum(acoustic_bands, 1e-18))
    overall = 10*np.log10(np.maximum(acoustic_bands.sum(axis=1), 1e-18))
    return np.column_stack((bands, bands[:, :3].mean(axis=1) - bands[:, -2:].mean(axis=1), overall))


def block_modulation(block):
    if len(block) < 3 * FRAME or len(block) % FRAME:
        raise ValueError("时序特征需要至少三个完整的音频帧")
    data = envelope(block)
    time = np.arange(len(data), dtype=np.float64)
    time -= time.mean()
    data -= data.mean(axis=0)
    data -= np.outer(time, (time @ data) / (time @ time))
    windows = np.hanning(len(data))
    fft_size = max(MIN_ENVELOPE_FFT, 1 << (len(data) - 1).bit_length())
    frequency = np.fft.rfftfreq(fft_size, 1 / ENVELOPE_RATE)
    psd = 2*np.abs(np.fft.rfft(data * windows[:, None], fft_size, axis=0))**2
    psd /= fft_size * (windows @ windows)
    powers = np.stack([psd[(frequency >= low) & (frequency < high)].sum(axis=0)
                       for low, high in MODULATION_BANDS])
    powers = np.log1p(powers)
    correl = []
    for lag in LAGS:
        a, b = data[:-lag], data[lag:]
        rs = np.sum(a*b, axis=0)/np.sqrt(np.maximum(np.sum(a*a, axis=0)*np.sum(b*b, axis=0), 1e-18))
        correl.append(rs)
    return np.r_[powers.ravel(), np.ravel(correl)], len(data)


def modulation(blocks):
    stats = [block_modulation(block) for block in blocks]
    if not stats:
        raise ValueError("时序特征需要合格的连续切割片段")
    values, lengths = zip(*stats, strict=True)
    return np.average(np.asarray(values), weights=lengths, axis=0)


def extract(archive_path, quality, reference_pairs, output):
    with np.load(reference_pairs, allow_pickle=False) as cached:
        ids = cached["records"]
    rows = {row["record_id"]: row for row in read_quality(quality)}
    measured = []
    with ZipFile(archive_path, metadata_encoding="gbk") as archive:
        for index, ident in enumerate(ids, 1):
            blocks = paired_blocks(archive, rows[ident])
            if not blocks:
                raise ValueError(f"{ident} 缺少共同切割区间")
            measured.append([modulation([block[:, :, pos].ravel() for block in blocks])
                             for pos in (0, 1)])
            if index % 100 == 0:
                print(f"已提取 {index}/{len(ids)} 刀的双路时序特征", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, records=ids, modulation=np.asarray(measured))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "quality", "reference_pairs", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    extract(args.archive, args.quality, args.reference_pairs, args.output)
