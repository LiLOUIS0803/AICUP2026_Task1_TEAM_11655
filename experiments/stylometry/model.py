import math

import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, channels), channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
        )

    def forward(self, x):
        return F.relu(x + self.layers(x))


class GameEncoder(nn.Module):
    """Encode black's before/after decisions, with explicit padding masks."""
    def __init__(self, channels=64, blocks=4, width=128, layers=2,
                 heads=4, embedding=128, dropout=0.1, aggregation="transformer", readout="global"):
        super().__init__()
        if (width % 2 or width % heads or aggregation not in ("transformer", "mean")
                or readout not in ("global", "action")):
            raise ValueError("Invalid encoder dimensions/aggregation")
        self.width, self.aggregation, self.readout = width, aggregation, readout
        self.cnn = nn.Sequential(
            nn.Conv2d(7, channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, channels), channels), nn.ReLU(),
            *(Residual(channels) for _ in range(blocks)),
        )
        # Parameter names of the original convolutions remain checkpoint-compatible.
        if readout == "global":
            self.cnn.append(nn.AdaptiveAvgPool2d(1))
            self.cnn.append(nn.Flatten())
        self.project = nn.Linear(channels + 2 if readout == "global" else channels*2+4, width)
        if aggregation == "transformer":
            layer = nn.TransformerEncoderLayer(
                width, heads, dim_feedforward=2*width, dropout=dropout,
                batch_first=True, norm_first=True,
            )
            self.sequence = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, embedding), nn.Tanh())

    def forward(self, planes, turns, passes, mask):
        if not mask.any(dim=1).all():
            raise ValueError("Every game window needs at least one valid decision")
        n, length, _, height, width = planes.shape
        # Do not run the CNN on padded tokens. This also saves GPU memory.
        valid = planes[mask]
        coords = torch.linspace(-1, 1, height, device=planes.device)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        xy = torch.stack((xx, yy)).expand(valid.shape[0], -1, -1, -1)
        visual = self.cnn(torch.cat((valid, xy), dim=1))
        if self.readout == "action":
            location = valid[:, 4:5]
            global_features = visual.mean((-1, -2))
            action_features = (visual * location).sum((-1, -2))
            # Pass has no board location; retain the explicit pass bit below.
            action_xy = (xy * location).sum((-1, -2))
            visual = torch.cat((global_features, action_features, action_xy), dim=-1)
        metadata = torch.stack((turns[mask]/400.0, passes[mask]), dim=-1)
        tokens = self.project(torch.cat((visual, metadata), dim=-1))
        sequence = tokens.new_zeros(n, length, self.width)
        sequence[mask] = tokens
        if self.aggregation == "transformer":
            frequencies = torch.exp(torch.arange(0, self.width, 2, device=planes.device)
                                    * (-math.log(10000.0)/self.width))
            angle = turns[..., None] * frequencies
            position = torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(-2)
            sequence = self.sequence(sequence + position, src_key_padding_mask=~mask)
        pooled = (sequence * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return F.normalize(self.output(pooled), dim=-1, eps=1e-8)


class GE2ELoss(nn.Module):
    """Softmax GE2E; positive centroids exclude the current game."""
    def __init__(self):
        super().__init__()
        self.raw_scale = nn.Parameter(torch.tensor(3.0))

    def logits(self, embeddings):
        players, games, _ = embeddings.shape
        if players < 2 or games < 2:
            raise ValueError("GE2E requires >=2 players and >=2 distinct games each")
        e = F.normalize(embeddings.float(), dim=-1, eps=1e-8)
        centers = F.normalize(e.mean(1), dim=-1, eps=1e-8)
        scores = torch.einsum("pmd,kd->pmk", e, centers)
        leave_one_out = F.normalize((e.sum(1, keepdim=True)-e)/(games-1), dim=-1, eps=1e-8)
        positive = (e * leave_one_out).sum(-1)
        diagonal = torch.eye(players, device=e.device, dtype=torch.bool)[:, None, :]
        scores = torch.where(diagonal, positive[..., None], scores)
        return (F.softplus(self.raw_scale) + 1e-6) * scores

    def forward(self, embeddings):
        scores = self.logits(embeddings)
        players, games, _ = scores.shape
        target = torch.arange(players, device=scores.device).repeat_interleave(games)
        return F.cross_entropy(scores.flatten(0, 1), target)
