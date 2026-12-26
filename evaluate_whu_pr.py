"""Compare WHU-CD score rankings and vary the visual threshold on shared candidates."""

import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from change_detection import (
    DIRECT_COSINE, FEATURE_AGGREGATION, GRIDOVCD,
    predict, semantic_evidence, visual_scores,
)
from evaluate import load_config, metrics, prepare, read_label, validate_inputs
from sam3_backend import CachedSAM3, FrozenSAM3


MODES = (DIRECT_COSINE, FEATURE_AGGREGATION)
VARIANTS = ("DirectCosine", "FeatureAggregation", GRIDOVCD.name)
THRESHOLDS = (np.arange(2001) / 1000).astype(np.float32)
SENSITIVITY_INDICES = np.arange(300, 501, 25)
ANCHOR = 400
MANUSCRIPT_F1_AT_040 = (47.12, 80.20, 90.51)


def evaluate(backend, image_dirs, label_dir, names, query):
    model = query["model"]
    words = tuple(dict.fromkeys(query["background"] + query["foreground"]))
    histograms = np.zeros((len(MODES), 2, len(THRESHOLDS)), dtype=np.int64)
    full_counts = np.zeros((len(SENSITIVITY_INDICES), 2), dtype=np.int64)
    anchor_counts = np.zeros((len(MODES), 2), dtype=np.int64)
    gt_pixels = candidate_gt_pixels = 0

    for pair_index, name in enumerate(names, 1):
        truth = read_label(label_dir / name, query["size"], query["label_encoding"])
        gt_pixels += np.count_nonzero(truth)
        temporal = []
        for side, folder in zip("AB", image_dirs):
            image = None
            if isinstance(backend, FrozenSAM3):
                with Image.open(folder / name) as source:
                    image = source.convert("RGB")
            temporal.append(backend.encode(image, words, f"{Path(name).stem}_{side}"))

        (response_a, feature_a), (response_b, feature_b) = temporal
        evidence = semantic_evidence(
            response_a, response_b, query["foreground"], query["background"],
            model["candidate_threshold"],
        )
        scores = visual_scores(feature_a, feature_b, MODES)
        positive = truth & evidence.union
        negative = ~truth & evidence.union
        candidate_gt_pixels += np.count_nonzero(positive)

        for mode_index, mode in enumerate(MODES):
            score = scores[mode]
            # Bin by the largest threshold passed, preserving the >= comparison.
            for label_index, mask in enumerate((positive, negative)):
                values = score[mask]
                bins = np.searchsorted(THRESHOLDS, values, side="right") - 1
                histograms[mode_index, label_index] += np.bincount(
                    bins, minlength=len(THRESHOLDS),
                )
                anchor_counts[mode_index, label_index] += np.count_nonzero(
                    values >= THRESHOLDS[ANCHOR]
                )

        for i, threshold in enumerate(THRESHOLDS[SENSITIVITY_INDICES]):
            mask = predict(evidence, scores, threshold, (GRIDOVCD,))[GRIDOVCD.name]
            tp = np.count_nonzero(mask & truth)
            full_counts[i] += (tp, np.count_nonzero(mask) - tp)

        if pair_index == 1 or pair_index % 10 == 0:
            print(f"{pair_index}/{len(names)} pairs", flush=True)

    counts = histograms[:, :, ::-1].cumsum(axis=-1)[:, :, ::-1]
    if not np.array_equal(counts[:, :, ANCHOR], anchor_counts):
        raise RuntimeError("Threshold-sweep counts disagree with direct counting at 0.40")
    if not np.all(counts[:, 0, 0] == candidate_gt_pixels):
        raise RuntimeError("Recall at threshold zero disagrees with candidate coverage")
    return counts, full_counts, gt_pixels, candidate_gt_pixels


def write_table(path, rows, gt_pixels):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("variant", "tau_v", "TP", "FP", "FN", "F1", "IoU", "P", "R"))
        for variant, index, (tp, fp) in rows:
            tp, fp = int(tp), int(fp)
            fn = gt_pixels - tp
            writer.writerow((variant, f"{index / 1000:.3f}", tp, fp, fn,
                             *metrics(tp, fp, fn).values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--data-root", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cache-dir", type=Path)
    source.add_argument("--sam3-repo", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)

    repo = Path(__file__).resolve().parent
    query = load_config(repo / "configs/cfg_whu_cd.py")
    if np.float32(query["model"]["visual_threshold"]) != THRESHOLDS[ANCHOR]:
        raise ValueError("Expected the manuscript visual threshold of 0.40 in cfg_whu_cd.py")
    data_root = (args.data_root or args.server_root / query["data_root"]).resolve()
    images, labels, names = prepare([query], data_root)
    validate_inputs(images, labels, names, [query], query["size"])

    if args.cache_dir:
        if args.checkpoint:
            parser.error("--checkpoint applies to live inference")
        backend = CachedSAM3(args.cache_dir)
        backend.validate(f"{Path(name).stem}_{side}" for name in names for side in "AB")
        source_info = {"cache_dir": str(backend.folder)}
    else:
        sam3_repo = args.sam3_repo or repo
        checkpoint = args.checkpoint or sam3_repo / "sam3_checkpoint/sam3.pt"
        if args.checkpoint is None and args.sam3_repo is None and not checkpoint.is_file():
            checkpoint = args.server_root / "OmniOVCD/sam3_checkpoint/sam3.pt"
        model = query["model"]
        backend = FrozenSAM3(sam3_repo, checkpoint, model["sam_resolution"],
                             model["confidence_threshold"], model["seed"])
        source_info = {"sam3_repo": str(sam3_repo.resolve()),
                       "checkpoint": str(checkpoint.resolve())}

    print(f"WHU-CD {query['split']}: {len(names)} pairs; "
          f"fixed tau_c={query['model']['candidate_threshold']}", flush=True)
    counts, full_counts, gt_pixels, candidate_gt_pixels = evaluate(
        backend, images, labels[0], names, query,
    )
    anchor_counts = [counts[i, :, ANCHOR] for i in range(len(MODES))]
    full_anchor_index = list(SENSITIVITY_INDICES).index(ANCHOR)
    anchor_counts.append(full_counts[full_anchor_index])
    at_040 = {
        variant: metrics(tp, fp, gt_pixels - tp)
        for variant, (tp, fp) in zip(VARIANTS, anchor_counts)
    }
    matches = all(
        f"{at_040[variant]['F1']:.2f}" == f"{expected:.2f}"
        for variant, expected in zip(VARIANTS, MANUSCRIPT_F1_AT_040)
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".whu-pr-", dir=output.parent) as staging:
        stage = Path(staging) / "results"
        stage.mkdir()
        write_table(stage / "pr_curve.csv", (
            (variant, i, counts[j, :, i])
            for j, variant in enumerate(VARIANTS[:2]) for i in range(len(THRESHOLDS))
        ), gt_pixels)
        write_table(stage / "threshold_sensitivity.csv", (
            (variant, i, full_counts[k] if j == len(MODES) else counts[j, :, i])
            for k, i in enumerate(SENSITIVITY_INDICES) for j, variant in enumerate(VARIANTS)
        ), gt_pixels)
        summary = dict(
            data_root=str(data_root), source=source_info, config=query, pairs=names,
            gt_pixels=gt_pixels, candidate_gt_pixels=candidate_gt_pixels,
            at_tau_v_040=at_040, matches_manuscript_f1_at_040=matches,
        )
        (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)

    for variant in VARIANTS:
        print(f"{variant} at tau_v=0.40: F1={at_040[variant]['F1']:.2f}%", flush=True)
    if not matches:
        print("The 0.40 scores differ from the manuscript. Check the source and configuration before comparison.",
              file=sys.stderr, flush=True)
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
