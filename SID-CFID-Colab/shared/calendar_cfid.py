"""Training-only CFID supervision for the RQ-VAE calendar comparison."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import dataset_name, digest, read_json


def load_cfid(archive, data, weight):
    directory = archive / "cfid/residual"
    manifest_path = directory / "training.json"
    manifest = read_json(manifest_path)
    path = directory / f"{dataset_name(data.metadata)}.cfid.json"
    if (manifest["variant"] != "residual" or manifest["cfid_sha256"] != digest(path)
            or manifest["input_manifest_sha256"] != digest(archive / "inputs/manifest.json")
            or manifest["codebook_design_sha256"] != data.metadata["codebook_design_sha256"]
            or manifest["teacher_sha256"] != digest(archive / "cfid/sasrec/training.json")):
        raise ValueError("CFID labels do not match the global training split or SASRec teacher")
    table = read_json(path)
    codes = np.asarray(list(table.values()))
    size = manifest["model_config"]["codebook_size"]
    if (list(table) != data.split.items or codes.shape != (len(data.split.items), 3)
            or codes.dtype.kind not in "iu" or codes.min() < 0 or codes.max() >= size):
        raise ValueError("CFID labels must align with the training catalog and have three valid digits")
    labels = torch.as_tensor(codes + size * np.arange(3), dtype=torch.long)
    settings = dict(variant="residual", weight=weight, size=size, ridge_alpha=manifest["alpha"],
                    manifest_sha256=digest(manifest_path),
                    teacher_sha256=manifest["teacher_sha256"], source_sha256=digest(Path(__file__)),
                    labels_sha256=sha256(labels.numpy().tobytes()).hexdigest())
    return labels, settings


class CFIDBranch(nn.Module):
    """Fork before the fourth decoder block. Only SID prefixes enter the shared layers."""

    def __init__(self, t5, size):
        super().__init__()
        if len(t5.decoder.block) != 4:
            raise ValueError("The Y decoder requires four T5 decoder blocks")
        self.block = deepcopy(t5.decoder.block[-1])
        self.norm = deepcopy(t5.decoder.final_layer_norm)
        self.dropout = nn.Dropout(t5.config.dropout_rate)
        self.head = nn.Linear(t5.config.d_model, 3 * size, bias=False)

    def forward(self, t5, outputs, mask):
        # The main branch also predicts the collision suffix and EOS. Neither gets a CFID label.
        shared = outputs.decoder_hidden_states[-2][:, :3]
        positions = torch.arange(shared.shape[1], device=shared.device)
        attention = t5.decoder.block[0].layer[0].SelfAttention
        bias = attention.compute_bias(len(positions), len(positions), device=shared.device)
        future = positions[None, :] > positions[:, None]
        bias = bias.masked_fill(future, torch.finfo(bias.dtype).min)
        hidden = self.block(shared, position_bias=bias, cache_position=positions,
                            encoder_hidden_states=outputs.encoder_last_hidden_state,
                            encoder_attention_mask=t5.decoder.invert_attention_mask(mask), use_cache=False)[0]
        return self.head(self.dropout(self.norm(hidden)))

    def loss(self, t5, outputs, mask, labels, seed):
        # Give the branch a separate dropout stream while matching the baseline's SID dropout.
        device = mask.device
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            if device.type == "cuda":
                torch.cuda.default_generators[device.index].manual_seed(seed)
            else:
                torch.default_generator.manual_seed(seed)
            logits = self(t5, outputs, mask)
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten())
