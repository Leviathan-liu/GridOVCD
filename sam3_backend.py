"""Read existing SAM3 caches or run a local frozen SAM3 checkpoint."""

import sys
from pathlib import Path

import numpy as np

from change_detection import FEATURE_SHAPE, TILE


def check_outputs(feature, responses):
    if feature.shape != FEATURE_SHAPE or not np.isfinite(feature).all():
        raise ValueError(f"Invalid SAM3 feature with shape {feature.shape}")
    for word, score in responses.items():
        if score.shape != (TILE, TILE) or not np.isfinite(score).all():
            raise ValueError(f"Invalid SAM3 response for {word!r}: {score.shape}")
    return responses, feature


class CachedSAM3:
    """Read the light-cache format with an image feature and three heads per word."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()

    def validate(self, tile_ids):
        for tile_id in tile_ids:
            path = self.folder / f"{tile_id}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)

    def encode(self, image, words, tile_id):
        path = self.folder / f"{tile_id}.npz"
        with np.load(path, allow_pickle=False) as cache:
            feature = cache["image_features"].astype(np.float16)
            responses = {}
            for word in words:
                try:
                    instance = cache[f"{word}__ref_instance_response"].astype(np.float32)
                    semantic = cache[f"{word}__ref_semantic_response"].astype(np.float32)
                    presence = np.float32(cache[f"{word}__ref_presence"].item())
                except KeyError as exc:
                    raise ValueError(f"{path} lacks the cached heads for {word!r}") from exc
                responses[word] = np.maximum(instance, semantic) * presence
        return check_outputs(feature, responses)


class FrozenSAM3:
    def __init__(self, repo, checkpoint, resolution, confidence, seed):
        repo = Path(repo).resolve()
        checkpoint = Path(checkpoint).resolve()
        bpe = repo / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"
        for required in (checkpoint, bpe, repo / "sam3/model_builder.py"):
            if not required.is_file():
                raise FileNotFoundError(required)
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("This benchmark requires CUDA with bfloat16 support")
        sys.path.insert(0, str(repo))
        import sam3.model_builder as builder
        import sam3.model.sam3_image_processor as processor_module

        for module in (builder, processor_module):
            if not Path(module.__file__).resolve().is_relative_to(repo):
                raise RuntimeError(f"SAM3 imported from an unexpected path: {module.__file__}")

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False

        model = builder.build_sam3_image_model(
            bpe_path=str(bpe), device="cuda", eval_mode=True,
            checkpoint_path=str(checkpoint), load_from_HF=False, enable_segmentation=True,
            enable_inst_interactivity=False, compile=False,
        ).eval().requires_grad_(False)
        self.processor = processor_module.Sam3Processor(
            model, resolution=resolution, device="cuda", confidence_threshold=confidence,
        )
        self.torch = torch

    def encode(self, image, words, tile_id):
        torch = self.torch
        processor = self.processor
        responses = {}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(image)
            feature = state["backbone_out"]["vision_features"][0]
            feature = feature.detach().float().cpu().numpy().astype(np.float16)
            for word in words:
                processor.reset_all_prompts(state)
                state = processor.set_text_prompt(prompt=word, state=state)
                masks, scores = state["masks_logits"], state["scores"]
                instance = masks.new_zeros((TILE, TILE))
                for mask, confidence in zip(masks, scores):
                    instance = torch.maximum(instance, mask[0] * confidence)
                semantic = state["semantic_mask_logits"].squeeze().float().cpu().numpy()
                presence = np.float32(state["presence_score"].squeeze().float().cpu().item())
                responses[word] = np.maximum(instance.float().cpu().numpy(), semantic) * presence
        return check_outputs(feature, responses)
