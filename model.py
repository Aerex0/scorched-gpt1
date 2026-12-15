"""
GPT-1: a decoder-only Transformer language model.

Take the decoder of "Attention Is All You Need", remove the encoder and the cross-attention
sublayer, and what is left is a stack of blocks with
    masked self-attention -> feed-forward
trained to predict the next token. That is GPT-1.

GPT-1 specifics implemented here:
  * Post-LayerNorm: x = LN(x + Sublayer(x)), the same placement as the original Transformer
  * GELU in the feed-forward network instead of ReLU
  * Learned positional embeddings instead of sinusoids
  * The output layer reuses (ties) the token embedding matrix
  * Weights initialised from N(0, 0.02)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.attention import CausalSelfAttention
from common.embeddings import GPTEmbeddings, position_ids_from_mask
from common.feed_forward import FeedForward
from common.layer_norm import LayerNorm


class GPT1Block(nn.Module):
    """One decoder block with Post-LayerNorm (LN applied after the residual add)."""

    def __init__(self, cfg):
        super().__init__()
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.context_len, cfg.dropout)
        self.ln1 = LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.ln2 = LayerNorm(cfg.d_model)

    def forward(self, x, attention_mask=None):
        x = self.ln1(x + self.attn(x, attention_mask))   # sublayer 1: masked self-attention
        x = self.ln2(x + self.ffn(x))                     # sublayer 2: feed-forward
        return x


class GPT1(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embeddings = GPTEmbeddings(cfg.vocab_size, cfg.context_len, cfg.d_model, cfg.dropout)
        self.blocks = nn.ModuleList([GPT1Block(cfg) for _ in range(cfg.n_layers)])

        # Language-model head: hidden state -> one score (logit) per vocabulary token.
        # Weight tying: it shares its matrix with the token embedding, which saves
        # vocab_size * d_model parameters and works as well or better.
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embeddings.token_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        # GPT-1: "a simple weight initialization of N(0, 0.02) was sufficient"
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, attention_mask=None):
        """
        idx:            (batch_size, seq_len) input token ids
        targets:        (batch_size, seq_len) next-token ids, or None at generation time.
                        Positions set to -100 are ignored by the loss (e.g. padding).
        attention_mask: (batch_size, seq_len) 1 = real token, 0 = <pad>, or None
        """
        position_ids = position_ids_from_mask(attention_mask) if attention_mask is not None else None
        x = self.embeddings(idx, position_ids)           # (batch_size, seq_len, d_model)
        for block in self.blocks:
            x = block(x, attention_mask)
        logits = self.lm_head(x)                         # (batch_size, seq_len, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy averaged over every predicted token in the batch
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)).float(), targets.view(-1), ignore_index=-100
            )
        return logits, loss


def count_parameters(cfg):
    """
    Count GPT-1 parameters from the config alone, without building the model, so we can
    report the paper-sized model without allocating it. tests/ checks that this matches
    sum(p.numel()) for a real (tiny) model.
    """
    d, d_ff, V, T, L = cfg.d_model, cfg.d_ff, cfg.vocab_size, cfg.context_len, cfg.n_layers
    embeddings = V * d + T * d                      # token + position tables (LM head is tied)
    attention = 4 * (d * d + d)                     # q, k, v, out projections (+ biases)
    feed_forward = (d * d_ff + d_ff) + (d_ff * d + d)
    layer_norms = 2 * (2 * d)                       # two LNs per block, gamma + beta each
    return embeddings + L * (attention + feed_forward + layer_norms)
