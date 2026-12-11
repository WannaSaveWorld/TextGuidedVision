import json
from pathlib import Path

import numpy as np
import torch

from .core import BoxHit


GROUNDING_MODEL = "IDEA-Research/grounding-dino-tiny"
GROUNDING_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
MOBILE_SAM_REVISION = "f706ad9c4eb7f219c00d9050e46328518ffb65d2"


def build_prompt(prompts, token_pooling="content"):
    spans = []
    pieces = []
    start = 0
    for prompt in prompts:
        first_word, separator, _ = prompt.phrase.partition(" ")
        prefix = len(first_word) + 1 if token_pooling == "content" and separator and first_word in {"a", "an", "the"} else 0
        spans.append((start + prefix, start + len(prompt.phrase)))
        piece = prompt.phrase + "."
        pieces.append(piece)
        start += len(piece) + 1
    return " ".join(pieces), spans


class GroundingDinoBackend:
    def __init__(self, detector, device, detector_size, mask_batch, token_pooling):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else "cpu" if device == "auto" else device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access it")
        detector = str(detector)
        opts = {"revision": GROUNDING_REVISION} if detector == GROUNDING_MODEL else {}
        self.processor = AutoProcessor.from_pretrained(detector, use_fast=True, **opts)
        self.processor.image_processor.size = {
            "shortest_edge": detector_size, "longest_edge": int(detector_size * 1.67),
        }
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(detector, **opts).to(self.device).eval()
        self.mask_batch = mask_batch
        self.token_pooling = token_pooling

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def reset_memory(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory_mib(self):
        if self.device.type == "cuda":
            return round(torch.cuda.max_memory_allocated(self.device) / (1024 * 1024), 2)
        return None

    def runtime(self):
        return {"device": str(self.device),
                "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
                "torch": torch.__version__, "cuda": torch.version.cuda}

    @torch.inference_mode()
    def detect(self, image, prompts, threshold):
        text, spans = build_prompt(prompts, self.token_pooling)
        tokenized = self.processor.tokenizer(text, return_offsets_mapping=True)
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
        if inputs.input_ids[0].tolist() != tokenized.input_ids:
            raise RuntimeError("Detector preprocessing changed prompt token alignment")
        if len(tokenized.input_ids) > self.detector.config.max_text_len:
            raise ValueError("Prompt exceeds the detector token limit. Reduce the number of phrases.")
        output = self.detector(**inputs)
        probabilities = output.logits[0].float().sigmoid()
        scores_by_class = []
        for start, end in spans:
            indices = [i for i, (left, right) in enumerate(tokenized.offset_mapping)
                       if left < end and right > start and left < right]
            if not indices:
                raise ValueError("A prompt phrase produced no usable tokens")
            scores_by_class.append(probabilities[:, indices].mean(dim=1))
        scores, classes = torch.stack(scores_by_class, dim=1).max(dim=1)
        selected = scores >= threshold
        cx, cy, w, h = output.pred_boxes[0][selected].float().unbind(dim=-1)
        boxes = torch.stack((cx-w/2, cy-h/2, cx+w/2, cy+h/2), dim=-1)
        width, height = image.size
        boxes *= boxes.new_tensor([width, height, width, height])
        return [BoxHit(prompts[index].label, tuple(box), score)
                for index, box, score in zip(classes[selected].tolist(), boxes.tolist(),
                                             scores[selected].tolist(), strict=True)]


class GroundedMobileSAM(GroundingDinoBackend):
    def __init__(self, sam_checkpoint, detector, device, detector_size, mask_batch, token_pooling="content"):
        from mobile_sam import SamPredictor, sam_model_registry

        super().__init__(detector, device, detector_size, mask_batch, token_pooling)
        if not Path(sam_checkpoint).is_file():
            raise FileNotFoundError(f"MobileSAM checkpoint missing: {sam_checkpoint}")
        sam = sam_model_registry["vit_t"]()
        sam.load_state_dict(torch.load(sam_checkpoint, weights_only=True, map_location="cpu"))
        self.predictor = SamPredictor(sam.to(self.device).eval())

    def runtime(self):
        return {**super().runtime(), "segmenter": "MobileSAM ViT-T",
                "mobile_sam_source_revision": MOBILE_SAM_REVISION}

    @torch.inference_mode()
    def masks(self, image, boxes):
        if not boxes:
            return []
        image_array = np.asarray(image)
        original_size = image_array.shape[:2]
        self.predictor.set_image(image_array)
        transformed = self.predictor.transform.apply_boxes_torch(
            torch.tensor(boxes, dtype=torch.float32, device=self.device), original_size
        )
        result = []
        try:
            for group in transformed.split(self.mask_batch):
                masks, quality, _ = self.predictor.predict_torch(
                    point_coords=None, point_labels=None, boxes=group, multimask_output=True,
                )
                best = quality.argmax(dim=1)
                rows = torch.arange(len(group), device=self.device)
                chosen = masks[rows, best].cpu().numpy()
                quality = quality[rows, best].float().tolist()
                result.extend(zip(chosen, quality, strict=True))
        finally:
            self.predictor.reset_image()
        return result


class GroundedSAM2(GroundingDinoBackend):
    def __init__(self, model_dir, detector, device, detector_size, mask_batch, token_pooling="content"):
        from transformers import Sam2Config, Sam2Model, Sam2Processor

        model_dir = Path(model_dir)
        config_data = json.loads((model_dir / "config.json").read_bytes())
        config_type = config_data.pop("model_type")
        if config_type not in {"sam2", "sam2_video"}:
            raise ValueError(f"Unsupported SAM 2 checkpoint type: {config_type}")
        super().__init__(detector, device, detector_size, mask_batch, token_pooling)
        self.sam2_processor = Sam2Processor.from_pretrained(str(model_dir))
        config = Sam2Config(**config_data)
        self.sam2 = Sam2Model.from_pretrained(str(model_dir), config=config).to(self.device).eval()

    def runtime(self):
        return {**super().runtime(), "segmenter": "SAM 2 image model",
                "segmenter_image_size": self.sam2.config.image_size}

    @torch.inference_mode()
    def masks(self, image, boxes):
        if not boxes:
            return []
        image_inputs = self.sam2_processor(images=image, return_tensors="pt")
        embeddings = self.sam2.get_image_embeddings(image_inputs.pixel_values.to(self.device))
        sizes = image_inputs.original_sizes
        result = []
        for first in range(0, len(boxes), self.mask_batch):
            group = boxes[first:first + self.mask_batch]
            model_inputs = self.sam2_processor(
                original_sizes=sizes, input_boxes=[[list(box) for box in group]], return_tensors="pt"
            )
            outputs = self.sam2(image_embeddings=embeddings, input_boxes=model_inputs.input_boxes.to(self.device),
                                multimask_output=True)
            best = outputs.iou_scores[0].argmax(dim=1)
            rows = torch.arange(len(group), device=self.device)
            selected = outputs.pred_masks[0, rows, best][None, :, None].cpu()
            masks = self.sam2_processor.post_process_masks(selected, sizes)[0][:, 0].numpy()
            quality = outputs.iou_scores[0, rows, best].tolist()
            result.extend(zip(masks, quality, strict=True))
        return result
