"""GridOVCD visual comparison and semantic grid refinement."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import label


TILE, GRID = 512, 72
FEATURE_SHAPE = (256, GRID, GRID)
CONNECTIVITY = np.ones((3, 3), dtype=bool)
AXIS_CELL = ((np.arange(TILE) + 0.5) * (GRID / TILE)).astype(np.int32)
CELL = (AXIS_CELL[:, None] * GRID + AXIS_CELL[None, :]).ravel()
CELL_AREA = np.bincount(CELL, minlength=GRID**2).astype(np.float32).reshape(GRID, GRID)
DIRECT_COSINE = "direct_cosine"
FEATURE_AGGREGATION = "feature_aggregation"
SCORE_SMOOTHING = "score_smoothing"


@dataclass(frozen=True)
class Variant:
    name: str
    score_mode: str
    high_filter: bool
    low_restore: bool


GRIDOVCD = Variant("GridOVCD", FEATURE_AGGREGATION, True, True)


def ablation_variants():
    return (
        Variant("DirectCosine", DIRECT_COSINE, False, False),
        Variant("DirectCosine+GridFilter", DIRECT_COSINE, True, False),
        Variant("DirectCosine+GridRecovery", DIRECT_COSINE, False, True),
        Variant("DirectCosine+GridFilter+GridRecovery", DIRECT_COSINE, True, True),
        Variant("FeatureAggregation", FEATURE_AGGREGATION, False, False),
        Variant("FeatureAggregation+GridFilter", FEATURE_AGGREGATION, True, False),
        Variant("FeatureAggregation+GridRecovery", FEATURE_AGGREGATION, False, True),
        GRIDOVCD,
        Variant("ScoreSmoothing", SCORE_SMOOTHING, False, False),
    )


def normalize(feature):
    feature = feature.astype(np.float32)
    norm = np.sqrt(np.sum(feature * feature, axis=0, keepdims=True, dtype=np.float32))
    return feature / np.maximum(norm, np.float32(1e-12))


def binomial(grid):
    """Apply the separable 3x3 binomial kernel along the two spatial axes."""
    padded = np.pad(grid, ((0, 0), (1, 1), (0, 0)), mode="edge")
    rows = (padded[:, :-2] + 2 * padded[:, 1:-1] + padded[:, 2:]) * np.float32(0.25)
    padded = np.pad(rows, ((0, 0), (0, 0), (1, 1)), mode="edge")
    return (padded[:, :, :-2] + 2 * padded[:, :, 1:-1] + padded[:, :, 2:]) * np.float32(0.25)


def upsample(grid):
    return np.asarray(
        Image.fromarray(grid).resize((TILE, TILE), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )


def cosine_difference(a, b):
    return np.clip(1 - np.sum(a * b, axis=0, dtype=np.float32), 0, 2)


def visual_scores(feature_a, feature_b, modes):
    if feature_a.shape != FEATURE_SHAPE or feature_b.shape != FEATURE_SHAPE:
        raise ValueError(f"Expected two image features shaped {FEATURE_SHAPE}")
    a, b = normalize(feature_a), normalize(feature_b)
    direct = cosine_difference(a, b)
    results = {}
    for mode in dict.fromkeys(modes):
        if mode == DIRECT_COSINE:
            grid = direct
        elif mode in (FEATURE_AGGREGATION, SCORE_SMOOTHING):
            if mode == FEATURE_AGGREGATION:
                grid = cosine_difference(normalize(binomial(a)), normalize(binomial(b)))
            else:
                grid = binomial(direct[None])[0]
            # Use direct dissimilarity on the outer grid ring.
            grid[[0, -1], :] = direct[[0, -1], :]
            grid[:, [0, -1]] = direct[:, [0, -1]]
        else:
            raise ValueError(f"Unknown score mode: {mode}")
        results[mode] = upsample(grid)
    return results


def grid_mean(mask):
    counts = np.bincount(CELL, weights=mask.ravel(), minlength=GRID**2)
    return counts.astype(np.float32).reshape(GRID, GRID) / CELL_AREA


def prompt_max(responses, words):
    result = responses[words[0]].copy()
    for word in words[1:]:
        np.maximum(result, responses[word], out=result)
    return result


@dataclass(frozen=True)
class SemanticEvidence:
    union: np.ndarray
    shared: np.ndarray
    flip_occupancy: tuple[np.ndarray, np.ndarray]
    restore_support: np.ndarray


def semantic_evidence(a, b, foreground, background, threshold):
    fa, ga = prompt_max(a, foreground), prompt_max(a, background)
    fb, gb = prompt_max(b, foreground), prompt_max(b, background)
    gate = np.float32(threshold)
    ma = (fa >= gate) & (fa > ga)
    mb = (fb >= gate) & (fb > gb)
    union, shared = ma | mb, ma & mb
    sa, sb = fa - ga, fb - gb
    flips = (union & (sa < 0) & (sb > 0), union & (sa > 0) & (sb < 0))
    occupancy = tuple(grid_mean(mask) for mask in flips)
    supported = np.zeros_like(union)
    for region, fraction in zip(flips, occupancy):
        ids, count = label(region, structure=CONNECTIVITY)
        area = np.bincount(ids.ravel(), minlength=count + 1)
        full_cells = region & (fraction.ravel()[CELL] == 1).reshape(region.shape)
        inner = np.bincount(ids[full_cells], minlength=count + 1)
        supported |= region & (2 * inner > area)[ids]
    return SemanticEvidence(union, shared, occupancy, supported)


def filter_high(high, low, evidence):
    pos, neg = evidence.flip_occupancy
    vote = upsample(grid_mean(evidence.shared & low) - pos - neg)
    ids, count = label(high, structure=CONNECTIVITY)
    totals = np.bincount(ids[high], weights=vote[high], minlength=count + 1)
    return high & ~(totals > 0)[ids]


def predict(evidence, scores, visual_threshold, variants):
    threshold = np.float32(visual_threshold)
    predictions = {}
    for mode in dict.fromkeys(v.score_mode for v in variants):
        group = [v for v in variants if v.score_mode == mode]
        high = evidence.union & (scores[mode] >= threshold)
        low = evidence.union & (scores[mode] < threshold)
        kept = filter_high(high, low, evidence) if any(v.high_filter for v in group) else high
        restored = low & evidence.restore_support
        for variant in group:
            mask = kept if variant.high_filter else high
            predictions[variant.name] = mask | restored if variant.low_restore else mask
    return predictions
