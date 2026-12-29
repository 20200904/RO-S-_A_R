"""P3: a COCO-pretrained person segmenter run zero-shot on the simulated safety-camera RGB.

torchvision LR-ASPP MobileNetV3-Large, weights COCO_WITH_VOC_LABELS_V1 (COCO train2017 images,
20 Pascal-VOC classes + background). Person probability = softmax score of the `person` class.
No training or fine-tuning on any sim data: only the input upscale factor and the probability
threshold are chosen on val, like the threshold of P1. A low score measures the gap between the
simulated mannequin and real people; it is a finding, not a bug.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

WEIGHTS = "LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1"


class P3:
    def __init__(self):
        from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights as W, lraspp_mobilenet_v3_large
        w = W.COCO_WITH_VOC_LABELS_V1
        self.model = lraspp_mobilenet_v3_large(weights=w).eval()
        self.person = w.meta["categories"].index("person")
        t = w.transforms()
        self.mean = torch.tensor(t.mean).view(1, 3, 1, 1)
        self.std = torch.tensor(t.std).view(1, 3, 1, 1)
        import hashlib
        from pathlib import Path
        f = Path(torch.hub.get_dir()) / "checkpoints" / Path(w.url).name
        self.meta = {"weights": WEIGHTS, "params": sum(p.numel() for p in self.model.parameters()),
                     "person_class": self.person, "reported_metrics": w.meta["_metrics"],
                     "weights_file": f.name, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}

    @torch.no_grad()
    def person_prob(self, rgb: np.ndarray, scale: int, batch: int = 16) -> np.ndarray:
        """(N,H,W,3) uint8 -> (N,H,W) person probability at the camera resolution."""
        out = []
        H, W = rgb.shape[1:3]
        for i in range(0, len(rgb), batch):
            x = torch.from_numpy(rgb[i:i + batch]).permute(0, 3, 1, 2).float() / 255.0
            if scale != 1:
                x = F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)
            logit = self.model((x - self.mean) / self.std)["out"]
            p = torch.softmax(logit, 1)[:, self.person:self.person + 1]
            if scale != 1:
                p = F.interpolate(p, size=(H, W), mode="bilinear", align_corners=False)
            out.append(p[:, 0].numpy())
        return np.concatenate(out)
