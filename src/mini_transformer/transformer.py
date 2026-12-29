
from __future__ import annotations

from torch import Tensor, nn

from mini_transformer.attention import KeyValue, MultiHeadCausalSelfAttention


class FeedForward(nn.Module):
    """
    Position-wise feed-forward network.

    Input:  (B, T, C)
    Output: (B, T, C)
    """

    def __init__(
        self,
        n_embd: int,
        dropout: float = 0.0,
        expansion_factor: int = 4,
    ) -> None:
        super().__init__()

        if n_embd <= 0:
            raise ValueError("n_embd must be positive.")

        if expansion_factor <= 0:
            raise ValueError("expansion_factor must be positive.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        hidden_dim = expansion_factor * n_embd

        self.network = nn.Sequential(
            nn.Linear(n_embd, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.network(x)


class TransformerBlock(nn.Module):
    """
    Pre-LayerNorm decoder Transformer block.

    Structure:
        x = x + attention(ln1(x))
        x = x + mlp(ln2(x))

    With use_cache=True the output is (x, present), where present is the
    attention layer's key/value cache. The feed-forward network works on each
    position independently, so it needs no cache.
    """

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.n_embd = n_embd

        self.ln1 = nn.LayerNorm(n_embd)

        self.attention = MultiHeadCausalSelfAttention(
            n_embd=n_embd,
            n_head=n_head,
            block_size=block_size,
            dropout=dropout,
        )

        self.ln2 = nn.LayerNorm(n_embd)

        self.feed_forward = FeedForward(
            n_embd=n_embd,
            dropout=dropout,
        )

    def forward(
        self,
        x: Tensor,
        past_key_value: KeyValue | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, KeyValue]:
        # Validate before ln1: LayerNorm would otherwise reject a wrong
        # embedding dimension with a RuntimeError before attention's own
        # checks run. Sequence length is still validated by attention,
        # since LayerNorm only inspects the last dimension.
        if x.ndim != 3:
            raise ValueError("Input must have shape (B, T, C).")

        if x.size(-1) != self.n_embd:
            raise ValueError(
                f"Expected {self.n_embd} channels, received {x.size(-1)}."
            )

        # Attention sublayer with residual connection.
        attended = self.attention(
            self.ln1(x),
            past_key_value=past_key_value,
            use_cache=use_cache,
        )

        if use_cache:
            attended, present = attended

        x = x + attended

        # Feed-forward sublayer with residual connection.
        x = x + self.feed_forward(self.ln2(x))

        if use_cache:
            return x, present

        return x
