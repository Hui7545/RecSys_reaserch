# RQ-VAE-Recommender (MIT). Imports adapted for the Colab package.
import torch

from ..data.schemas import SeqBatch
from einops import rearrange
from functools import cached_property
from ..modules.encoder import MLP
from ..modules.loss import CategoricalReconstuctionLoss
from ..modules.loss import ReconstructionLoss
from ..modules.normalize import l2norm
from ..modules.quantize import Quantize
from ..modules.quantize import QuantizeForwardMode
from huggingface_hub import PyTorchModelHubMixin
from typing import List
from typing import NamedTuple
from torch import nn
from torch import Tensor

torch.set_float32_matmul_precision("high")


class RqVaeOutput(NamedTuple):
    embeddings: Tensor
    residuals: Tensor
    sem_ids: Tensor
    quantize_loss: Tensor


class RqVaeComputedLosses(NamedTuple):
    loss: Tensor
    reconstruction_loss: Tensor
    rqvae_loss: Tensor
    embs_norm: Tensor
    p_unique_ids: Tensor


class RqVae(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        hidden_dims: List[int],
        codebook_size: int,
        codebook_kmeans_init: bool = True,
        codebook_normalize: bool = False,
        codebook_sim_vq: bool = False,
        codebook_mode: QuantizeForwardMode = QuantizeForwardMode.GUMBEL_SOFTMAX,
        n_layers: int = 3,
        commitment_weight: float = 0.25,
        n_cat_features: int = 18,
        mlp_activation: str = "relu",
        decoder_output_normalize: bool = False,
        pca_skip: bool = False,
    ) -> None:
        self._config = {
            key: value for key, value in locals().items()
            if key not in {"self", "__class__"}
        }

        super().__init__()

        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.hidden_dims = hidden_dims
        self.n_layers = n_layers
        self.codebook_size = codebook_size
        self.commitment_weight = commitment_weight
        self.n_cat_feats = n_cat_features

        self.layers = nn.ModuleList(
            modules=[
                Quantize(
                    embed_dim=embed_dim,
                    n_embed=codebook_size,
                    forward_mode=codebook_mode,
                    do_kmeans_init=codebook_kmeans_init,
                    codebook_normalize=i == 0 and codebook_normalize,
                    sim_vq=codebook_sim_vq,
                    commitment_weight=commitment_weight,
                )
                for i in range(n_layers)
            ]
        )

        self.encoder = MLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            out_dim=embed_dim,
            normalize=codebook_normalize,
            activation=mlp_activation,
        )

        self.decoder = MLP(
            input_dim=embed_dim,
            hidden_dims=hidden_dims[-1::-1],
            out_dim=input_dim,
            normalize=decoder_output_normalize and self.n_cat_feats == 0 and not pca_skip,
            activation=mlp_activation,
        )

        self.register_buffer("feature_mean", None)
        self.register_buffer("feature_basis", None)
        self._configure_pca(pca_skip, decoder_output_normalize)

        self.reconstruction_loss = (
            CategoricalReconstuctionLoss(n_cat_features)
            if n_cat_features != 0
            else ReconstructionLoss()
        )

    @cached_property
    def config(self) -> dict:
        return self._config

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    def load_pretrained(self, path: str) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        config = state.get("model_config", {})
        # Activation and L2 normalization do not appear in state_dict keys.
        # Restore explicitly recorded settings before using the loaded tokenizer.
        if any(key in config for key in ("mlp_activation", "decoder_output_normalize", "pca_skip")):
            activation = config.get("mlp_activation", self.config["mlp_activation"])
            decoder_norm = config.get("decoder_output_normalize", self.config["decoder_output_normalize"])
            self.encoder.configure_stateless_layers(
                activation=activation, normalize=self.config["codebook_normalize"],
            )
            pca_skip = config.get("pca_skip", self.config["pca_skip"])
            self.decoder.configure_stateless_layers(
                activation=activation, normalize=decoder_norm and self.n_cat_feats == 0 and not pca_skip,
            )
            self._configure_pca(pca_skip, decoder_norm)
            self.config.update(mlp_activation=activation, decoder_output_normalize=decoder_norm, pca_skip=pca_skip)
        self.load_state_dict(state["model"])
        for layer in self.layers:
            layer.kmeans_initted = True
        print(f"---Loaded RQVAE Iter {state['iter']}---")

    def _configure_pca(self, enabled: bool, decoder_normalized: bool) -> None:
        if not enabled:
            self.feature_mean, self.feature_basis = None, None
        elif self.n_cat_feats or not decoder_normalized or self.config["codebook_normalize"]:
            raise ValueError("PCA skip requires continuous features and a unit-norm decoder.")
        elif self.feature_basis is None:
            weight = next(self.encoder.parameters())
            self.feature_mean = weight.new_zeros(self.input_dim)
            self.feature_basis = weight.new_zeros(self.input_dim, self.embed_dim)

    def encode(self, x: Tensor) -> Tensor:
        if self.feature_basis is None:
            return self.encoder(x)
        centered = x - self.feature_mean
        return 0.2 * (centered @ self.feature_basis + self.encoder(centered))

    def decode(self, x: Tensor) -> Tensor:
        if self.feature_basis is None:
            return self.decoder(x)
        z = 5.0 * x
        return l2norm(self.feature_mean + z @ self.feature_basis.T + self.decoder(z))

    def get_semantic_ids(self, x: Tensor, gumbel_t: float = 0.001) -> RqVaeOutput:
        x = x.to(next(self.encoder.parameters()).dtype)
        res = self.encode(x)

        quantize_loss = 0
        embs, residuals, sem_ids = [], [], []

        for layer in self.layers:
            residuals.append(res)
            quantized = layer(res, temperature=gumbel_t)
            quantize_loss += quantized.loss
            emb, id = quantized.embeddings, quantized.ids
            res = res - emb
            sem_ids.append(id)
            embs.append(emb)

        return RqVaeOutput(
            embeddings=rearrange(embs, "b h d -> h d b"),
            residuals=rearrange(residuals, "b h d -> h d b"),
            sem_ids=rearrange(sem_ids, "b d -> d b"),
            quantize_loss=quantize_loss,
        )

    def item_losses(self, x: Tensor, gumbel_t: float) -> tuple[Tensor, Tensor, RqVaeOutput]:
        """Per-item loss terms, without computing duplicate-ID debug statistics."""
        quantized = self.get_semantic_ids(x, gumbel_t)
        x_hat = self.decode(quantized.embeddings.sum(axis=-1))
        if self.n_cat_feats:
            x_hat = torch.cat(
                [l2norm(x_hat[..., : -self.n_cat_feats]), x_hat[..., -self.n_cat_feats :]],
                axis=-1,
            )
        return self.reconstruction_loss(x_hat, x), quantized.quantize_loss, quantized

    def forward(
        self, batch: SeqBatch, gumbel_t: float, reduction: str = "mean"
    ) -> RqVaeComputedLosses:
        reconstruction_loss, rqvae_loss, quantized = self.item_losses(batch.x, gumbel_t)
        embs = quantized.embeddings
        loss = reconstruction_loss + rqvae_loss
        if reduction == "mean":
            loss = loss.mean()
            reconstruction_loss = reconstruction_loss.mean()
            rqvae_loss = rqvae_loss.mean()
        elif reduction != "none":
            raise ValueError(f"Unsupported loss reduction: {reduction!r}")

        with torch.no_grad():
            # Compute debug ID statistics
            embs_norm = embs.norm(dim=1)
            p_unique_ids = (
                ~torch.triu(
                    (
                        rearrange(quantized.sem_ids, "b d -> b 1 d")
                        == rearrange(quantized.sem_ids, "b d -> 1 b d")
                    ).all(axis=-1),
                    diagonal=1,
                )
            ).all(axis=1).sum() / quantized.sem_ids.shape[0]

        return RqVaeComputedLosses(
            loss=loss,
            reconstruction_loss=reconstruction_loss,
            rqvae_loss=rqvae_loss,
            embs_norm=embs_norm,
            p_unique_ids=p_unique_ids,
        )
