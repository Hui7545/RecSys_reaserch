# RQ-VAE-Recommender (MIT). Imports adapted for the Colab package.
from ..modules.normalize import L2NormalizationLayer
from typing import List
from torch import nn
from torch import Tensor


_ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU}


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        out_dim: int,
        dropout: float = 0.0,
        normalize: bool = False,
        activation: str = "relu",
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.out_dim = out_dim
        self.dropout = dropout
        self.activation = activation
        self._validate_activation(activation)

        dims = [self.input_dim] + self.hidden_dims + [self.out_dim]

        self.mlp = nn.Sequential()
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            self.mlp.append(nn.Linear(in_d, out_d, bias=False))
            if i != len(dims) - 2:
                self.mlp.append(_ACTIVATIONS[activation]())
                if dropout != 0:
                    self.mlp.append(nn.Dropout(dropout))
        self.mlp.append(L2NormalizationLayer() if normalize else nn.Identity())

    @staticmethod
    def _validate_activation(activation: str) -> None:
        if activation not in _ACTIVATIONS:
            raise ValueError(f"Unsupported MLP activation: {activation!r}")

    def configure_stateless_layers(self, *, activation: str, normalize: bool) -> None:
        """Apply stateless architecture fields without replacing linear weights."""
        self._validate_activation(activation)
        for i, layer in enumerate(self.mlp):
            if isinstance(layer, tuple(_ACTIVATIONS.values())):
                self.mlp[i] = _ACTIVATIONS[activation]().train(self.training)
        self.mlp[-1] = (L2NormalizationLayer() if normalize else nn.Identity()).train(self.training)
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        assert x.shape[-1] == self.input_dim, (
            f"Invalid input dim: Expected {self.input_dim}, found {x.shape[-1]}"
        )
        return self.mlp(x)
