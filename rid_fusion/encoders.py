"""Seeded projections for auxiliary RID embeddings, independent of physical fusion.

Weights are initialized, not trained. Each target and timestamp gets its own
sequence of protocol vectors, with independent attention weights per head.
"""

from __future__ import annotations
from dataclasses import replace
from collections.abc import Iterable
import math
import numpy as np
from typing import Optional
from rid_fusion.models import SpatioTemporalToken, ProtocolType, FusedToken
from rid_fusion.tokenizer import Tokenizer


class ProtocolSpecificEncoder:
    """
    Applies a protocol-specific projection to token embeddings.
    This allows the model to learn protocol-specific representations
    before the cross-modal fusion step.
    """

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.02, (input_dim, hidden_dim))
        self.b = np.zeros(hidden_dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (N, input_dim) or (input_dim,) → (N, hidden_dim) or (hidden_dim,)"""
        if x.ndim == 1:
            x = x.reshape(1, -1)
            return (x @ self.W + self.b).flatten()
        return x @ self.W + self.b


class MultiHeadCrossAttention:
    """Scaled dot-product attention over the protocol sequence."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        seed: int = 0,
    ):
        self.d_model = d_model
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
            raise ValueError(
                "d_model must be positive and divisible by a positive n_heads"
            )
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        rng = np.random.default_rng(seed)
        self.W_q = rng.normal(0, 0.02, (d_model, d_model))
        self.W_k = rng.normal(0, 0.02, (d_model, d_model))
        self.W_v = rng.normal(0, 0.02, (d_model, d_model))
        self.W_o = rng.normal(0, 0.02, (d_model, d_model))

    def forward(
        self,
        query: np.ndarray,
        key: np.ndarray,
        value: np.ndarray,
        context_bias: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return one row per query for an unbatched sequence of source vectors.

        The additive mask must broadcast to (heads, queries, keys). Negative
        infinity masks a key. Each query must retain at least one finite score.
        """

        def project(rows: np.ndarray, weights: np.ndarray) -> np.ndarray:
            rows = np.atleast_2d(rows)
            if rows.ndim != 2 or rows.shape[1] != self.d_model or not len(rows):
                raise ValueError("expected nonempty vectors of width d_model")
            return (
                (rows @ weights)
                .reshape(len(rows), self.n_heads, self.d_k)
                .transpose(1, 0, 2)
            )

        q = project(query, self.W_q)
        k = project(key, self.W_k)
        v = project(value, self.W_v)
        if k.shape[1] != v.shape[1]:
            raise ValueError("key and value lengths must match")
        scores = q @ k.transpose(0, 2, 1) / math.sqrt(self.d_k)
        if mask is not None:
            scores += mask
        maximum = scores.max(axis=-1, keepdims=True)
        if not np.isfinite(maximum).all():
            raise ValueError("each query needs a finite maximum attention score")
        weights = np.exp(scores - maximum)
        weights /= weights.sum(axis=-1, keepdims=True)
        output = (weights @ v).transpose(1, 0, 2).reshape(q.shape[1], self.d_model)
        if context_bias is not None:
            output += 0.1 * context_bias
        return output @ self.W_o


class FusionEncoder:
    """Encode simulated protocol readings without mixing tracks or timestamps."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        seed: int = 0,
    ):
        self.tokenizer = Tokenizer(hidden_dim=d_model, seed=seed)
        self.d_model = d_model

        rng = np.random.default_rng(seed + 100)

        # Protocol-specific encoders (one per supported protocol)
        self.protocol_encoders = {
            ProtocolType.WIFI_BEACON: ProtocolSpecificEncoder(
                d_model, d_model, seed + 1
            ),
            ProtocolType.BLE_ADVB: ProtocolSpecificEncoder(d_model, d_model, seed + 2),
            ProtocolType.NR_BROADCAST: ProtocolSpecificEncoder(
                d_model, d_model, seed + 3
            ),
            ProtocolType.LORAWAN: ProtocolSpecificEncoder(d_model, d_model, seed + 4),
        }

        self.attention = MultiHeadCrossAttention(d_model, n_heads, seed + 10)

        # Per-modality projection matrices — learn which dimensions of the
        # full embedding contribute to Q (spatial), K (temporal), V (signal)
        limit = np.sqrt(6.0 / (d_model * 2))
        self.W_spatial = rng.uniform(-limit, limit, (d_model, d_model))
        self.W_temporal = rng.uniform(-limit, limit, (d_model, d_model))
        self.W_signal = rng.uniform(-limit, limit, (d_model, d_model))

    def encode_protocol_specific(
        self,
        tokens: list[SpatioTemporalToken],
        t0: float = 0.0,
    ) -> np.ndarray:
        """Encode token fields relative to t0, then project by protocol."""
        embeddings = self.tokenizer.encode_batch(tokens, t0)
        for i, token in enumerate(tokens):
            encoder = self.protocol_encoders.get(token.protocol)
            if encoder is None:
                raise ValueError(f"No semantic encoder for {token.protocol.value}")
            embeddings[i] = encoder.forward(embeddings[i])
        return embeddings

    def fuse_tokens(
        self, tokens: Iterable[SpatioTemporalToken], t0: float = 0.0
    ) -> list[FusedToken]:
        """Pool repeated measurements per protocol before attending across sources."""
        groups: dict[
            tuple[float, str], dict[ProtocolType, list[SpatioTemporalToken]]
        ] = {}
        for token in tokens:
            sources = groups.setdefault((token.timestamp_utc, token.drone_id), {})
            sources.setdefault(token.protocol, []).append(token)

        result = []
        for (timestamp, drone_id), sources in sorted(groups.items()):
            vectors = []
            for batch in sources.values():
                encoded = self.encode_protocol_specific(batch, t0)
                vectors.append(encoded[0] if len(batch) == 1 else encoded.mean(axis=0))
            if len(vectors) == 1:
                fused = vectors[0]
            else:
                # Retain one key/value per source until after softmax. Pooling
                # them first makes every attention distribution a singleton.
                stacked = np.stack(vectors)
                fused = self.attention.forward(
                    stacked @ self.W_spatial,
                    stacked @ self.W_temporal,
                    stacked @ self.W_signal,
                ).mean(axis=0)
            result.append(
                FusedToken(
                    drone_id=drone_id,
                    timestamp_utc=timestamp,
                    embedding=fused.tolist(),
                    source_protocols=list(sources),
                )
            )
        return result

    def fuse(
        self,
        wifi_tokens: list[SpatioTemporalToken],
        ble_tokens: list[SpatioTemporalToken],
        nr_tokens: list[SpatioTemporalToken],
        t0: float = 0.0,
        wind_speed: Optional[float] = None,
        precip: Optional[float] = None,
        visibility: Optional[float] = None,
    ) -> list[FusedToken]:
        """Three-source compatibility API with optional weather overrides."""
        overrides = {
            name: value
            for name, value in (
                ("wind_speed_ms", wind_speed),
                ("precipitation_mmh", precip),
                ("visibility_m", visibility),
            )
            if value is not None
        }
        tokens = wifi_tokens + ble_tokens + nr_tokens
        if overrides:
            tokens = [replace(token, **overrides) for token in tokens]
        return self.fuse_tokens(tokens, t0)
