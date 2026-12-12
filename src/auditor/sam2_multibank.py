"""
src/auditor/sam2_multibank.py
Training-free Forward In-Context SAM 2.1 / MedSAM 2 Multi-Bank inference engine with:
  1. Pre-computed, immutable per-bank spatial memory (`maskmem_features`, `maskmem_pos_enc`)
     and object pointer (`obj_ptr`) caching on GPU (Frames 0..K-1 computed once per bank).
  2. Permutation-invariant conditioning (`uniform_tpos_enc=True`) across unordered reference
     scans (neutralizes sequential video recency bias on object pointers).
  3. Zero-prompt single-frame target propagation sharing target backbone features across all
     M=3 banks and aggregating predictions via pixel-wise majority vote (>= 2 of 3).
"""

from dataclasses import dataclass
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.metrics.faz_metrics import compute_dual_axis_audit_metrics


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class CachedMemoryBank:
    """Holds pre-encoded SAM 2 conditioning outputs for K reference scans in one bank."""

    bank_id: str
    subject_ids: List[int]
    native_hw: Tuple[int, int]
    cond_frame_outputs: Dict[int, Dict[str, Any]]


class SAM2MultiBankAuditor:
    """Frozen SAM 2 / MedSAM 2 Multi-Bank Forward In-Context segmentation auditor."""

    def __init__(
        self,
        hf_model_id: str = "facebook/sam2.1-hiera-large",
        device: str = "cuda:0",
        uniform_tpos_enc: bool = True,
        mask_threshold: float = 0.0,
        consensus_min_votes: int = 2,
        hf_filename: Optional[str] = None,
        config_file: Optional[str] = None,
        ckpt_path: Optional[str] = None,
        hydra_overrides_extra: Optional[Sequence[str]] = None,
    ):
        from sam2.build_sam import (
            HF_MODEL_ID_TO_FILENAMES,
            build_sam2_video_predictor,
            build_sam2_video_predictor_hf,
        )

        self.hf_model_id = hf_model_id
        self.hf_filename = hf_filename
        self.config_file = config_file
        self.ckpt_path = ckpt_path
        self.hydra_overrides_extra = list(hydra_overrides_extra) if hydra_overrides_extra is not None else []
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.uniform_tpos_enc = bool(uniform_tpos_enc)
        self.mask_threshold = float(mask_threshold)
        self.consensus_min_votes = int(consensus_min_votes)

        if ckpt_path is not None or hf_filename is not None or config_file is not None:
            resolved_cfg = config_file
            if resolved_cfg is None:
                if hf_model_id not in HF_MODEL_ID_TO_FILENAMES:
                    raise ValueError(
                        f"config_file must be provided when hf_model_id={hf_model_id!r} "
                        "is not in HF_MODEL_ID_TO_FILENAMES."
                    )
                resolved_cfg = HF_MODEL_ID_TO_FILENAMES[hf_model_id][0]

            resolved_ckpt = ckpt_path
            eff_hf_filename = hf_filename
            if resolved_ckpt is None and eff_hf_filename is None and hf_model_id in HF_MODEL_ID_TO_FILENAMES:
                eff_hf_filename = HF_MODEL_ID_TO_FILENAMES[hf_model_id][1]
            if resolved_ckpt is None and eff_hf_filename is not None:
                from huggingface_hub import hf_hub_download

                try:
                    resolved_ckpt = hf_hub_download(
                        repo_id=hf_model_id,
                        filename=eff_hf_filename,
                        local_files_only=True,
                    )
                except Exception:
                    resolved_ckpt = hf_hub_download(
                        repo_id=hf_model_id,
                        filename=eff_hf_filename,
                        local_files_only=False,
                    )
            if resolved_ckpt is None:
                raise ValueError(
                    f"Could not resolve checkpoint for hf_model_id={hf_model_id!r} (provide ckpt_path or hf_filename)."
                )

            self.predictor = build_sam2_video_predictor(
                config_file=resolved_cfg,
                ckpt_path=resolved_ckpt,
                device=str(self.device),
                hydra_overrides_extra=list(self.hydra_overrides_extra),
            )
        else:
            try:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                self.predictor = build_sam2_video_predictor_hf(
                    hf_model_id,
                    device=str(self.device),
                    hydra_overrides_extra=list(self.hydra_overrides_extra),
                )
            except Exception:
                os.environ.pop("HF_HUB_OFFLINE", None)
                self.predictor = build_sam2_video_predictor_hf(
                    hf_model_id,
                    device=str(self.device),
                    hydra_overrides_extra=list(self.hydra_overrides_extra),
                )
            finally:
                os.environ.pop("HF_HUB_OFFLINE", None)

        self.predictor.eval()
        for p in self.predictor.parameters():
            p.requires_grad_(False)

        self.predictor.max_cond_frames_in_attn = -1
        if self.uniform_tpos_enc:
            self.predictor.add_tpos_enc_to_obj_ptrs = False

        self.image_size = int(self.predictor.image_size)
        self.num_parameters = int(sum(p.numel() for p in self.predictor.parameters()))
        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.cached_banks: List[CachedMemoryBank] = []

    @classmethod
    def from_auditor_spec(
        cls,
        spec: Dict[str, Any],
        device: str = "cuda:0",
    ) -> "SAM2MultiBankAuditor":
        """Builds a frozen multi-bank auditor from a declarative YAML model specification dict."""
        return cls(
            hf_model_id=str(spec.get("hf_model_id", "facebook/sam2.1-hiera-large")),
            device=str(device),
            uniform_tpos_enc=bool(spec.get("uniform_tpos_enc", True)),
            mask_threshold=float(spec.get("mask_threshold", 0.0)),
            consensus_min_votes=int(spec.get("consensus_min_votes", 2)),
            hf_filename=spec.get("hf_filename"),
            config_file=spec.get("config_file"),
            ckpt_path=spec.get("ckpt_path"),
            hydra_overrides_extra=spec.get("hydra_overrides_extra"),
        )

    @staticmethod
    def load_grayscale_image(image_or_path: Any) -> np.ndarray:
        """Loads a superficial OCTA scan as a 2D array."""
        if isinstance(image_or_path, (str, os.PathLike)):
            arr = np.array(Image.open(image_or_path))
        else:
            arr = np.asarray(image_or_path)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return arr

    @staticmethod
    def load_binary_mask(mask_or_path: Any) -> np.ndarray:
        """Loads a binary FAZ mask strictly in {0, 1} uint8."""
        if isinstance(mask_or_path, (str, os.PathLike)):
            arr = np.array(Image.open(mask_or_path))
        else:
            arr = np.asarray(mask_or_path)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return (arr > 0).astype(np.uint8)

    def _preprocess_image_tensor(self, gray_img: np.ndarray) -> torch.Tensor:
        """Replicates 2D grayscale image to 3 channels, resizes to `image_size`, and applies ImageNet norm."""
        img_f = np.asarray(gray_img, dtype=np.float32)
        if img_f.max() > 1.0:
            img_f = img_f / 255.0
        t = torch.from_numpy(img_f).to(self.device)
        t = t.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
        if t.shape[-2:] != (self.image_size, self.image_size):
            t = F.interpolate(
                t,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        return (t - self._mean) / self._std

    def _encode_image_features(
        self, img_tensor: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[Tuple[int, int]]]:
        """Runs Hiera image encoder and prepares multi-scale flattened vision features."""
        backbone_out = self.predictor.forward_image(img_tensor)
        _, vision_feats, vision_pos_embeds, feat_sizes = self.predictor._prepare_backbone_features(backbone_out)
        return vision_feats, vision_pos_embeds, feat_sizes

    @torch.inference_mode()
    def build_and_cache_bank(
        self,
        bank_id: str,
        ref_items: Sequence[Dict[str, Any]],
    ) -> CachedMemoryBank:
        """Encodes Frames 0..K-1 with clean FAZ masks once and caches immutable memory tensors."""
        if len(ref_items) == 0:
            raise ValueError("Cannot build an empty SAM 2 memory bank.")

        cond_frame_outputs: Dict[int, Dict[str, Any]] = {}
        subject_ids: List[int] = []
        native_hw: Optional[Tuple[int, int]] = None

        for frame_idx, item in enumerate(ref_items):
            gray = self.load_grayscale_image(item["image"])
            mask = self.load_binary_mask(item["mask"])
            if gray.shape != mask.shape:
                raise ValueError(f"Bank {bank_id} frame {frame_idx}: image {gray.shape} != mask {mask.shape}")
            if native_hw is None:
                native_hw = (int(gray.shape[0]), int(gray.shape[1]))

            img_tensor = self._preprocess_image_tensor(gray)
            vision_feats, vision_pos_embeds, feat_sizes = self._encode_image_features(img_tensor)

            mask_t = torch.from_numpy(mask).float().to(self.device).unsqueeze(0).unsqueeze(0)
            if mask_t.shape[-2:] != (self.image_size, self.image_size):
                mask_resized = F.interpolate(
                    mask_t,
                    size=(self.image_size, self.image_size),
                    mode="nearest-exact",
                )
            else:
                mask_resized = mask_t

            empty_out_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
            current_out = self.predictor.track_step(
                frame_idx=frame_idx,
                is_init_cond_frame=True,
                current_vision_feats=vision_feats,
                current_vision_pos_embeds=vision_pos_embeds,
                feat_sizes=feat_sizes,
                point_inputs=None,
                mask_inputs=mask_resized,
                output_dict=empty_out_dict,
                num_frames=len(ref_items) + 1,
                track_in_reverse=False,
                run_mem_encoder=True,
            )

            cond_frame_outputs[frame_idx] = {
                "maskmem_features": current_out["maskmem_features"].detach().clone(),
                "maskmem_pos_enc": [p.detach().clone() for p in current_out["maskmem_pos_enc"]],
                "pred_masks": current_out["pred_masks"].detach().clone(),
                "obj_ptr": current_out["obj_ptr"].detach().clone(),
                "object_score_logits": current_out["object_score_logits"].detach().clone(),
            }
            subject_ids.append(int(item.get("subject_id", frame_idx)))

        assert native_hw is not None
        return CachedMemoryBank(
            bank_id=bank_id,
            subject_ids=subject_ids,
            native_hw=native_hw,
            cond_frame_outputs=cond_frame_outputs,
        )

    def set_banks(self, banks_items: Dict[str, Sequence[Dict[str, Any]]]) -> None:
        """Builds and stores all M disjoint memory banks on the auditor."""
        self.cached_banks = [
            self.build_and_cache_bank(bank_id=bid, ref_items=items)
            for bid, items in banks_items.items()
        ]

    @torch.inference_mode()
    def predict_single_bank_from_features(
        self,
        bank: CachedMemoryBank,
        vision_feats: List[torch.Tensor],
        vision_pos_embeds: List[torch.Tensor],
        feat_sizes: List[Tuple[int, int]],
        target_hw: Tuple[int, int],
    ) -> Dict[str, Any]:
        """Propagates target Frame K (zero prompts) conditioned on `bank` using shared backbone features."""
        k_frames = len(bank.cond_frame_outputs)
        read_only_output_dict = {
            "cond_frame_outputs": bank.cond_frame_outputs,
            "non_cond_frame_outputs": {},
        }

        _, sam_outputs, _, _ = self.predictor._track_step(
            frame_idx=k_frames,
            is_init_cond_frame=False,
            current_vision_feats=vision_feats,
            current_vision_pos_embeds=vision_pos_embeds,
            feat_sizes=feat_sizes,
            point_inputs=None,
            mask_inputs=None,
            output_dict=read_only_output_dict,
            num_frames=k_frames + 1,
            track_in_reverse=False,
            prev_sam_mask_logits=None,
        )

        ious = sam_outputs[2]
        high_res_logits = sam_outputs[4]
        object_score_logits = sam_outputs[6]

        pred_iou = float(torch.clamp(ious.max(dim=-1).values, 0.0, 1.0).item())
        obj_prob = float(torch.sigmoid(object_score_logits).item())
        effective_c = pred_iou * obj_prob if obj_prob < 0.5 else pred_iou

        if high_res_logits.shape[-2:] != target_hw:
            native_logits = F.interpolate(
                high_res_logits,
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            )
        else:
            native_logits = high_res_logits

        logit_map = native_logits[0, 0].cpu().numpy().astype(np.float32)
        prob_map = torch.sigmoid(native_logits[0, 0]).cpu().numpy().astype(np.float32)
        bin_mask = (native_logits[0, 0] > self.mask_threshold).to(torch.uint8).cpu().numpy()

        return {
            "bank_id": bank.bank_id,
            "binary_mask": bin_mask,
            "prob_map": prob_map,
            "logit_map": logit_map,
            "pred_iou": float(effective_c),
            "raw_iou": pred_iou,
            "obj_prob": obj_prob,
        }

    @torch.inference_mode()
    def audit_sample(
        self,
        target_image: Any,
        gt_mask: Optional[Any] = None,
        banks: Optional[Sequence[CachedMemoryBank]] = None,
        fov: Optional[str] = None,
        nsd_tau_px: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Runs zero-prompt multi-bank propagation and computes consensus + auditing metrics."""
        active_banks = list(banks) if banks is not None else self.cached_banks
        if len(active_banks) != 3:
            raise ValueError(f"SAM2MultiBankAuditor requires M=3 active banks, got {len(active_banks)}.")

        gray = self.load_grayscale_image(target_image)
        target_hw = (int(gray.shape[0]), int(gray.shape[1]))
        eff_fov = fov if fov is not None else ("6M" if target_hw == (400, 400) else "3M")

        img_tensor = self._preprocess_image_tensor(gray)
        vision_feats, vision_pos_embeds, feat_sizes = self._encode_image_features(img_tensor)

        bank_preds = [
            self.predict_single_bank_from_features(
                bank=b,
                vision_feats=vision_feats,
                vision_pos_embeds=vision_pos_embeds,
                feat_sizes=feat_sizes,
                target_hw=target_hw,
            )
            for b in active_banks
        ]

        bank_masks = [p["binary_mask"] for p in bank_preds]
        bank_ious = [p["pred_iou"] for p in bank_preds]
        stacked = np.stack(bank_masks, axis=0)
        consensus_mask = (stacked.sum(axis=0) >= self.consensus_min_votes).astype(np.uint8)
        mean_prob_map = np.mean([p["prob_map"] for p in bank_preds], axis=0).astype(np.float32)
        mean_logit_map = np.mean([p["logit_map"] for p in bank_preds], axis=0).astype(np.float32)

        result: Dict[str, Any] = {
            "bank_predictions": bank_preds,
            "consensus_mask": consensus_mask,
            "mean_prob_map": mean_prob_map,
            "mean_logit_map": mean_logit_map,
        }

        if gt_mask is not None:
            gt_bin = self.load_binary_mask(gt_mask)
            metrics = compute_dual_axis_audit_metrics(
                gt_mask=gt_bin,
                bank_masks=bank_masks,
                bank_ious=bank_ious,
                consensus_min_votes=self.consensus_min_votes,
                fov=eff_fov,
                nsd_tau_px=nsd_tau_px,
            )
            result.update(metrics)

        return result
