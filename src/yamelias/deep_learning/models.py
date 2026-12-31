"""The networks. Each one takes the output of ``features.make_batch`` and returns one score per label.

``torch`` arrives as an argument, so that importing this module does not need it.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

from yamelias.core.config import DeepLearningConfig
from yamelias.core.errors import StepExecutionError

PAD = 0


def require_torch() -> Any:
    """Import PyTorch, or say how to install it."""
    try:
        import torch
    except ImportError as exc:
        raise StepExecutionError(
            code="YAM-RUN-007",
            stage="deep_learning",
            origin="deep_learning",
            cause="PyTorch is not installed.",
            hint='Install the deep learning extra: pip install -e ".[dl]"',
        ) from exc
    return torch


def no_autocast(torch: Any, device: str) -> Any:
    """Keep fp32 inside. Autocast is never on for Apple devices, and older versions refuse even to turn it off."""
    return nullcontext() if device == "mps" else torch.autocast(device, enabled=False)


def build_model(torch: Any, config: DeepLearningConfig, *, input_size: int, labels: int) -> Any:
    """Build the network. ``input_size`` is the vocabulary size, or the length of a text vector for ``mlp``."""
    if config.architecture == "mlp":
        return _build_mlp(torch, config, input_size, labels)
    if config.architecture == "textcnn":
        return _build_textcnn(torch, config, input_size, labels)
    return _build_recurrent(torch, config, input_size, labels)


def _head(torch: Any, config: DeepLearningConfig, size: int, labels: int) -> Any:
    """Build the ``hidden_dims`` layers and the output layer."""
    nn = torch.nn
    layers: list[Any] = []
    for hidden in config.hidden_dims:
        layers.append(nn.Linear(size, hidden))
        if config.batch_norm:
            layers.append(nn.BatchNorm1d(hidden))
        if config.layer_norm:
            layers.append(nn.LayerNorm(hidden))
        layers += [nn.ReLU(), nn.Dropout(config.dropout)]
        size = hidden
    return nn.Sequential(*layers, nn.Linear(size, labels))


def _build_mlp(torch: Any, config: DeepLearningConfig, input_size: int, labels: int) -> Any:
    class MLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = _head(torch, config, input_size, labels)

        def forward(self, vectors: Any) -> Any:
            return self.head(vectors)

    return MLP()


def _build_textcnn(torch: Any, config: DeepLearningConfig, vocab_size: int, labels: int) -> Any:
    nn = torch.nn
    widest = max(config.kernel_sizes)

    class TextCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, config.embedding_dim, padding_idx=PAD)
            self.convolutions = nn.ModuleList(
                nn.Conv1d(config.embedding_dim, config.num_filters, size) for size in config.kernel_sizes
            )
            self.dropout = nn.Dropout(config.dropout)
            self.head = _head(torch, config, config.num_filters * len(config.kernel_sizes), labels)

        def forward(self, tokens: Any, lengths: Any) -> Any:
            if tokens.shape[1] < widest:
                tokens = nn.functional.pad(tokens, (0, widest - tokens.shape[1]), value=PAD)
            embedded = self.dropout(self.embedding(tokens)).transpose(1, 2)
            pooled = []
            for convolution, size in zip(self.convolutions, config.kernel_sizes):
                found = convolution(embedded).relu()
                # Windows that only see padding do not count: a text gets the same scores in any batch.
                starts = torch.arange(found.shape[2], device=tokens.device)
                outside = starts[None, :] >= (lengths - size + 1).clamp(min=1)[:, None]
                pooled.append(found.masked_fill(outside[:, None, :], float("-inf")).amax(dim=2))
            return self.head(self.dropout(torch.cat(pooled, dim=1)))

    return TextCNN()


def _build_recurrent(torch: Any, config: DeepLearningConfig, vocab_size: int, labels: int) -> Any:
    nn = torch.nn
    layer = nn.LSTM if config.architecture == "bilstm" else nn.GRU
    directions = 2 if config.bidirectional else 1

    class Recurrent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, config.embedding_dim, padding_idx=PAD)
            self.recurrent = layer(
                config.embedding_dim,
                config.hidden_dim,
                num_layers=config.num_layers,
                bidirectional=config.bidirectional,
                batch_first=True,
                dropout=config.dropout if config.num_layers > 1 else 0.0,
            )
            self.dropout = nn.Dropout(config.dropout)
            self.head = _head(torch, config, config.hidden_dim * directions, labels)

        def forward(self, tokens: Any, lengths: Any) -> Any:
            embedded = self.dropout(self.embedding(tokens))
            # Always in fp32: with bf16, CUDA runs these layers in fp16, whose small gradients become zero.
            with no_autocast(torch, tokens.device.type):
                packed = nn.utils.rnn.pack_padded_sequence(
                    embedded.float(), lengths.cpu(), batch_first=True, enforce_sorted=False
                )
                states, last = self.recurrent(packed)
            last = last[0] if isinstance(last, tuple) else last
            return self.head(self.dropout(self._pool(states, last, lengths)))

        def _pool(self, states: Any, last: Any, lengths: Any) -> Any:
            if config.pooling == "last":
                return torch.cat(tuple(last[-directions:]), dim=1)
            padded, _ = nn.utils.rnn.pad_packed_sequence(states, batch_first=True)
            outside = (torch.arange(padded.shape[1], device=padded.device)[None, :] >= lengths[:, None])[:, :, None]
            if config.pooling == "max":
                return padded.masked_fill(outside, float("-inf")).amax(dim=1)
            return padded.masked_fill(outside, 0.0).sum(dim=1) / lengths[:, None]

    return Recurrent()
