"""
GPT-1 configurations.

PAPER is what "Improving Language Understanding by Generative Pre-Training" (Radford et al.,
2018) used. It is here for documentation and the parameter-count printout only. Do NOT train it
on a laptop: we never even instantiate it, the count is computed analytically.

TINY is a scaled-down model with the same architecture that trains in minutes on a laptop GPU
(or a few times slower on CPU). Use it to check that everything learns, then scale it up on a
cloud GPU by editing the numbers or passing CLI flags to train.py.
"""
from dataclasses import dataclass, asdict


@dataclass
class GPTConfig:
    # --- Model ---
    vocab_size: int = 2000      # BPE vocabulary size (tokens)
    context_len: int = 256      # max tokens the model can see at once
    n_layers: int = 4           # number of decoder blocks
    d_model: int = 256          # embedding / hidden size
    n_heads: int = 4            # attention heads (d_model / n_heads = d_head)
    d_ff: int = 1024            # feed-forward inner size (4 * d_model)
    dropout: float = 0.1        # residual, embedding and attention dropout

    # --- Training ---
    batch_size: int = 32
    lr: float = 6e-4            # peak learning rate (after warmup)
    min_lr_ratio: float = 0.0   # GPT-1 annealed to 0 with a cosine schedule
    warmup_steps: int = 100
    max_steps: int = 2000
    weight_decay: float = 0.01  # GPT-1: "modified L2 regularization, w = 0.01, on all non bias or gain weights"
    betas: tuple = (0.9, 0.999) # plain Adam defaults
    grad_clip: float = 1.0      # not in the paper, but cheap insurance for small runs
    stride: int = 128           # step between training windows (< context_len = overlapping windows)

    def to_dict(self):
        return asdict(self)


# Paper: 12 layers, 768 hidden, 12 heads, 3072 FFN, 512 context, ~40k BPE merges,
# Adam with max lr 2.5e-4, linear warmup over 2000 updates then cosine to 0,
# minibatches of 64 sequences of 512 tokens, 100 epochs on BooksCorpus.
PAPER = GPTConfig(
    vocab_size=40478, context_len=512, n_layers=12, d_model=768, n_heads=12, d_ff=3072,
    dropout=0.1, batch_size=64, lr=2.5e-4, warmup_steps=2000, max_steps=100_000,
    weight_decay=0.01, stride=512,
)

# Laptop-sized: ~3.7M parameters, trains in a few minutes on a 4 GB GPU.
TINY = GPTConfig()

CONFIGS = {"paper": PAPER, "tiny": TINY}


if __name__ == "__main__":
    from model import count_parameters
    for name, cfg in CONFIGS.items():
        print(f"GPT-1 {name.upper():5s}: {count_parameters(cfg) / 1e6:8.2f}M parameters")
