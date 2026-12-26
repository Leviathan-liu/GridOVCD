"""Run a single query or a batch of SECOND queries with shared SAM3 responses."""

import argparse
import csv
import json
import runpy
from dataclasses import asdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from change_detection import (
    GRIDOVCD, GRID, TILE, ablation_variants,
    predict, semantic_evidence, visual_scores,
)
from sam3_backend import CachedSAM3, FrozenSAM3


def load_config(path):
    path = path.resolve()
    config = runpy.run_path(str(path))
    base = runpy.run_path(str(path.parent / config["_base_"]))
    model = {**base["model"], **config["model"]}
    class_file = path.parent / model["classname_path"]
    groups = [tuple(w.strip() for w in line.split(",") if w.strip())
              for line in class_file.read_text(encoding="utf-8-sig").splitlines()]
    if len(groups) != 2 or not all(groups):
        raise ValueError(f"Expected background and foreground prompt lines: {class_file}")
    for key in ("visual_threshold", "candidate_threshold"):
        if not 0 <= model[key] <= (2 if key == "visual_threshold" else 1):
            raise ValueError(f"Invalid {key} in {path}")
    return dict(config["dataset"], model=model, background=groups[0],
                foreground=groups[1], config=str(path))


def read_label(path, size, encoding):
    with Image.open(path) as image:
        if image.size != (size, size):
            raise ValueError(f"Expected {size} x {size} label: {path}")
        if encoding == "levir":
            a = np.asarray(image)
            if a.ndim == 3:
                a = a[..., :3].max(axis=-1)
            return a >= 128 if a.max() > 1 else a != 0
        a = np.asarray(image if encoding == "binary01" else image.convert("L"))
    peak = int(a.max())
    allowed = (0, 1) if encoding == "binary01" else (0, 1, 255)
    if a.ndim != 2 or peak not in allowed or np.any((a != 0) & (a != peak)):
        raise ValueError(f"Invalid binary label: {path}")
    return a != 0


def prepare(configs, data_root):
    ref = configs[0]
    for query in configs[1:]:
        for key in ("name", "split", "data_root", "image_a", "image_b", "size", "expected_pairs"):
            if query[key] != ref[key]:
                raise ValueError("Batch queries must share the same dataset and images")
        for key in ("sam_resolution", "confidence_threshold", "seed", "visual_threshold"):
            if query["model"][key] != ref["model"][key]:
                raise ValueError(f"Batch queries must share {key}")
    if len({c["category"] for c in configs}) != len(configs):
        raise ValueError("Duplicate category configurations")
    size = ref["size"]
    if size not in (512, 1024):
        raise ValueError("Expected 512 or 1024 pixel square images")

    images = tuple(data_root / ref[key] for key in ("image_a", "image_b"))
    labels = [data_root / query["label_dir"] for query in configs]
    names = sorted(p.name for p in images[0].glob("*.png"))
    if len(names) != ref["expected_pairs"]:
        raise ValueError(f"{images[0]} contains {len(names)} pairs, expected {ref['expected_pairs']}")
    for folder in (*images[1:], *labels):
        if {p.name for p in folder.glob("*.png")} != set(names):
            raise ValueError(f"Image names and label names differ: {folder}")
    return images, labels, names


def tile_boxes(size):
    if size == TILE:
        yield "", (0, 0, TILE, TILE)
    else:
        for tag, (y, x) in zip(("_TL", "_TR", "_BL", "_BR"), product((0, TILE), repeat=2)):
            yield tag, (x, y, x + TILE, y + TILE)


def variants_for(model, mode):
    if mode == "ablation":
        return ablation_variants()
    if (model["score_mode"], model["high_filter"], model["low_restore"]) != (
        GRIDOVCD.score_mode, GRIDOVCD.high_filter, GRIDOVCD.low_restore
    ):
        raise ValueError("GridOVCD requires feature aggregation, grid filtering, and grid recovery")
    return (GRIDOVCD,)


def validate_inputs(images, labels, names, configs, size):
    totals = np.zeros(len(configs), dtype=np.int64)
    for name in names:
        for folder in images:
            with Image.open(folder / name) as image:
                if image.size != (size, size):
                    raise ValueError(f"Unexpected image dimensions: {folder / name}")
        for i, (folder, query) in enumerate(zip(labels, configs)):
            totals[i] += np.count_nonzero(read_label(folder / name, size, query["label_encoding"]))
    for query, total in zip(configs, totals):
        expected = query.get("expected_gt")
        if expected is not None and total != expected:
            raise ValueError(f"{query['category']} has {total} positive pixels, expected {expected}")


def evaluate_pair(backend, images, labels, name, configs, variants, size, words):
    truths = [
        read_label(folder / name, size, q["label_encoding"])
        for folder, q in zip(labels, configs)
    ]
    pair = np.zeros((len(configs), len(variants), 3), dtype=np.int64)
    rgb = [None, None]
    if isinstance(backend, FrozenSAM3):
        for i, folder in enumerate(images):
            with Image.open(folder / name) as im:
                rgb[i] = im.convert("RGB")
    stem = Path(name).stem
    for tag, box in tile_boxes(size):
        a, fa = backend.encode(rgb[0].crop(box) if rgb[0] is not None else None,
                               words, f"{stem}{tag}_A")
        b, fb = backend.encode(rgb[1].crop(box) if rgb[1] is not None else None,
                               words, f"{stem}{tag}_B")
        scores = visual_scores(fa, fb, [v.score_mode for v in variants])
        x, y, x_end, y_end = box
        for i, (q, truth) in enumerate(zip(configs, truths)):
            m = q["model"]
            gt = truth[y:y_end, x:x_end]
            evidence = semantic_evidence(a, b, q["foreground"], q["background"],
                                         m["candidate_threshold"])
            masks = predict(evidence, scores, m["visual_threshold"], variants)
            for j, variant in enumerate(variants):
                mask = masks[variant.name]
                tp = np.count_nonzero(mask & gt)
                pair[i, j] += (tp, np.count_nonzero(mask) - tp, np.count_nonzero(gt) - tp)
    return pair


def metrics(tp, fp, fn):
    tp, fp, fn = map(int, (tp, fp, fn))
    return dict(
        F1=200 * tp / max(2 * tp + fp + fn, 1),
        IoU=100 * tp / max(tp + fp + fn, 1),
        P=100 * tp / max(tp + fp, 1),
        R=100 * tp / max(tp + fn, 1),
    )


def report(path, totals, configs, variants):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("category", "variant", "F1", "IoU", "P", "R", "TP", "FP", "FN"))
        for j, variant in enumerate(variants):
            measured = []
            for i, query in enumerate(configs):
                counts = totals[i, j]
                values = metrics(*counts)
                measured.append(tuple(values.values()))
                writer.writerow((query["category"], variant.name, *values.values(), *counts))
            if len(configs) > 1:
                writer.writerow(("macro", variant.name, *np.mean(measured, axis=0), "", "", ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, nargs="+", required=True)
    parser.add_argument("--mode", choices=("gridovcd", "ablation"), default="gridovcd")
    parser.add_argument("--server-root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--data-root", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cache-dir", type=Path)
    source.add_argument("--sam3-repo", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    configs = [load_config(path) for path in args.config]
    ref = configs[0]
    root = (args.data_root or args.server_root / ref["data_root"]).resolve()
    images, labels, names = prepare(configs, root)
    size = ref["size"]
    variants = variants_for(ref["model"], args.mode)
    words = tuple(dict.fromkeys(w for q in configs for key in ("background", "foreground") for w in q[key]))
    validate_inputs(images, labels, names, configs, size)
    print(f"PREFLIGHT_PASS {ref['name']} {ref['split']} {len(names)} pairs, "
          f"{len(configs)} queries, {len(variants)} variants", flush=True)
    if args.check_only:
        return
    if args.output is None:
        parser.error("--output is required for evaluation")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if args.cache_dir:
        backend = CachedSAM3(args.cache_dir)
        backend.validate(
            f"{Path(name).stem}{tag}_{side}"
            for name in names for tag, _ in tile_boxes(size) for side in ("A", "B")
        )
    else:
        repo = args.sam3_repo or Path(__file__).resolve().parent
        local_checkpoint = repo / "sam3_checkpoint/sam3.pt"
        checkpoint = args.checkpoint or local_checkpoint
        if args.checkpoint is None and args.sam3_repo is None and not checkpoint.is_file():
            checkpoint = args.server_root / "OmniOVCD/sam3_checkpoint/sam3.pt"
        model = ref["model"]
        backend = FrozenSAM3(repo, checkpoint, model["sam_resolution"],
                             model["confidence_threshold"], model["seed"])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gridovcd-", dir=output.parent) as staging:
        stage = Path(staging) / "results"
        stage.mkdir()
        totals = np.zeros((len(configs), len(variants), 3), dtype=np.int64)
        with (stage / "per_pair.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("pair", "category", "variant", "TP", "FP", "FN"))
            for index, name in enumerate(names, 1):
                counts = evaluate_pair(backend, images, labels, name, configs, variants, size, words)
                totals += counts
                for i, query in enumerate(configs):
                    for j, variant in enumerate(variants):
                        writer.writerow((name, query["category"], variant.name, *counts[i, j]))
                if index == 1 or index % 10 == 0 or index == len(names):
                    print(f"{index}/{len(names)} {name}", flush=True)
        report(stage / "metrics.csv", totals, configs, variants)
        metadata = dict(method="GridOVCD", data_root=str(root), configs=configs, pairs=names,
                        variants=[asdict(v) for v in variants], tile=TILE, grid=GRID,
                        source=dict(cache_dir=str(backend.folder)) if args.cache_dir else
                        dict(sam3_repo=str(repo.resolve()), checkpoint=str(checkpoint.resolve())),
                        algorithm=dict(kernel=[[1, 2, 1], [2, 4, 2], [1, 2, 1]],
                                       kernel_divisor=16, connectivity=8, grid_support=">0.5"))
        (stage / "resolved_config.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(f"EVAL_COMPLETE {output / 'metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()
