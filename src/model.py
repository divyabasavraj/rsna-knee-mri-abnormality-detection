"""2.5D attention-MIL model.

Each slice is fed to a pretrained 2D CNN as a 3-channel image made of
(slice-1, slice, slice+1) so the network sees a little 3D context ("2.5D").
Per plane, an attention layer learns which slices matter and pools them into
one vector (multiple-instance learning). The three plane vectors are
concatenated and mapped to 12 logits.

pos_embed=True adds a learned vector per (plane, slice index) to the slice features
before pooling. Attention-MIL on its own ignores slice ORDER (shuffle the slices and
the output is identical), so it can't know whether a tear is in the medial or lateral
half of a sagittal stack. With canonical orientation (orientation.py) slice index
means the same anatomy in every knee, and the embedding lets the model use it.
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPool(nn.Module):
    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, feats):  # feats: (B, N, dim)
        w = torch.softmax(self.score(feats), dim=1)  # (B, N, 1) weights sum to 1 over slices
        return (w * feats).sum(dim=1)


class KneeModel(nn.Module):
    def __init__(self, backbone: str = "resnet18", n_targets: int = 12, pretrained: bool = True,
                 pos_embed: bool = False, depth: int = 32, grad_checkpoint: bool = False):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, in_chans=3)
        if grad_checkpoint:
            # Don't keep every intermediate activation for the backward pass - recompute them instead.
            # ~30% slower, but a big network then fits in GPU memory (one study = 96 slice images).
            self.backbone.set_grad_checkpointing(True)
        dim = self.backbone.num_features
        # starts at zero, so at step 0 the model behaves exactly like the version without it
        self.pos = nn.Parameter(torch.zeros(3, depth, dim)) if pos_embed else None
        self.pools = nn.ModuleList([AttentionPool(dim) for _ in range(3)])  # one per plane
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(3 * dim, n_targets))

    @staticmethod
    def to_2p5d(vol):  # vol: (B, D, H, W) -> (B, D, 3, H, W) with neighbouring slices as channels
        prev = torch.cat([vol[:, :1], vol[:, :-1]], dim=1)
        nxt = torch.cat([vol[:, 1:], vol[:, -1:]], dim=1)
        return torch.stack([prev, vol, nxt], dim=2)

    def forward(self, x):  # x: (B, 3 planes, D, H, W)
        B, P, D, H, W = x.shape
        plane_vecs = []
        for p in range(P):
            imgs = self.to_2p5d(x[:, p]).reshape(B * D, 3, H, W)
            feats = self.backbone(imgs).reshape(B, D, -1)
            if self.pos is not None:
                feats = feats + self.pos[p, :D]
            plane_vecs.append(self.pools[p](feats))
        return self.head(torch.cat(plane_vecs, dim=1))


def masked_bce(logits, y, mask):
    """BCE that ignores unknown (NaN) labels."""
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)
