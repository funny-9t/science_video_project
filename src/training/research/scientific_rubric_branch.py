"""Isolated models for Rubric-guided Scientific Branch experiments."""

from __future__ import annotations

import torch
from torch import nn

from experiments.scientific.run_scientific_s0 import ATTRS, HP


INPUT_DIM = 1540
SHARED_DIM = 224
ADAPTER_DIM = 32
EVIDENCE_DIM = 768
CAPACITY_SHARED_DIM = 327
WRONG_RUBRIC_PERMUTATION = (2, 3, 0, 1)  # info<-access, topic<-interest, access<-info, interest<-topic


class RubricFourAdapter(nn.Module):
    """R1: exact R0 trunk plus shared evidence projection and per-attribute fusion."""

    def __init__(self, wrong_rubric: bool = False) -> None:
        super().__init__()
        self.wrong_rubric = wrong_rubric
        self.projection = nn.Linear(INPUT_DIM, SHARED_DIM)
        self.evidence_projection = nn.Linear(EVIDENCE_DIM, SHARED_DIM)
        self.layer_norm = nn.LayerNorm(SHARED_DIM)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(HP["dropout"])
        self.adapters = nn.ModuleList([
            nn.Sequential(nn.Linear(SHARED_DIM, ADAPTER_DIM), nn.ReLU(), nn.Linear(ADAPTER_DIM, 1))
            for _ in ATTRS
        ])

    def forward(self, base: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        shared = self.dropout(self.activation(self.projection(base)))
        evidence = evidence[:, WRONG_RUBRIC_PERMUTATION] if self.wrong_rubric else evidence
        evidence = self.dropout(self.activation(self.evidence_projection(evidence)))
        outputs = [adapter(self.layer_norm(shared + evidence[:, index])) for index, adapter in enumerate(self.adapters)]
        return torch.sigmoid(torch.cat(outputs, dim=-1))


class CapacityControlFourAdapter(nn.Module):
    """R0C: text/audit-only parameter control, fixed before observing validation."""

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(INPUT_DIM, CAPACITY_SHARED_DIM)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(HP["dropout"])
        self.adapters = nn.ModuleList([
            nn.Sequential(nn.Linear(CAPACITY_SHARED_DIM, ADAPTER_DIM), nn.ReLU(), nn.Linear(ADAPTER_DIM, 1))
            for _ in ATTRS
        ])

    def forward(self, base: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        del evidence
        shared = self.dropout(self.activation(self.projection(base)))
        return torch.sigmoid(torch.cat([adapter(shared) for adapter in self.adapters], dim=-1))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
