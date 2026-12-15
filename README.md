# GPT-1 from scratch

A small, readable PyTorch implementation of GPT-1 ("Improving Language Understanding by
Generative Pre-Training", Radford et al., 2018). It doesn't use `nn.MultiheadAttention`,
`nn.TransformerDecoder` or `nn.LayerNorm`: attention, LayerNorm, BPE and the training loop are
all written out by hand, with comments.

The model architecture matches the paper, but the default config is scaled down so it trains on a
laptop. The paper-sized config exists only to print its parameter count.

## From the encoder–decoder Transformer to GPT-1

| | Transformer (2017) | GPT-1 (2018) |
|---|---|---|
| Stacks | encoder + decoder | decoder only |
| Sublayers per block | self-attn, cross-attn, FFN | masked self-attn, FFN |
| Task | translation (source → target) | next-token prediction on raw text |
| LayerNorm | post-LN | post-LN (same) |
| FFN activation | ReLU | GELU |
| Positions | fixed sinusoids | learned embeddings |
| Output layer | separate | tied to the token embedding |
| Tokenizer | word / BPE | character BPE, ~40k merges |

The idea is to drop the encoder and the cross-attention. What's left is a stack that reads text left to
right and predicts the next token. GPT-1 pretrains this on a large corpus (BooksCorpus), then fine-tunes it on
each downstream task. This repo covers the pretraining part.

## Layout

```
common/
  attention.py      causal multi-head self-attention (causal + padding mask)
  feed_forward.py   Linear -> GELU -> Linear
  layer_norm.py     LayerNorm by hand
  embeddings.py     token + learned positional embeddings
  bpe_tokenizer.py  GPT-1 style BPE (characters + </w> end-of-word marker)
  dataset.py        long token stream -> (input, target) windows
  lr_schedule.py    linear warmup + cosine decay
  optim.py          AdamW, no weight decay on biases / LayerNorm
  trainer.py        training loop (mixed precision, clipping, eval, checkpoints)
  generate.py       greedy / temperature / top-k / top-p sampling
  checkpoint.py     save / load, loss history CSV
config.py           PAPER and TINY configs
model.py            GPT-1 blocks + model, analytic parameter count
train.py            train on TinyShakespeare
sample.py           generate from a checkpoint
plot_loss.py        loss curves from the history CSV
download_data.py    fetch TinyShakespeare (~1.1 MB) into data/
tests/              pytest suite
```

## Configs

| config | layers | d_model | heads | context | vocab | parameters |
|---|---|---|---|---|---|---|
| PAPER (reference only) | 12 | 768 | 12 | 512 | 40,478 | 116.5M |
| TINY (default) | 4 | 256 | 4 | 256 | 2,000 | 3.74M |

`python config.py` prints both counts. The paper count is computed from the config; the
117M model is never built.

## Usage

```bash
uv sync
uv run python download_data.py                 # TinyShakespeare -> data/
uv run python train.py                         # TINY, auto device, bf16/fp16 when on a GPU
uv run python train.py --device cpu --max-steps 300
uv run python sample.py --prompt "JULIET:" --top-p 0.9
uv run python plot_loss.py                     # runs/gpt1/loss_curves.png
uv run pytest
```

Any config field can be overridden from the command line, which is how to scale up on a
cloud GPU:

```bash
uv run python train.py --n-layers 8 --d-model 512 --n-heads 8 --d-ff 2048 --context-len 512 \
    --batch-size 64 --max-steps 10000 --vocab-size 8000
```

Training prints train/val loss every `--eval-interval` steps and a sample every
`--sample-interval` steps. It saves the best checkpoint to `runs/gpt1/best_model.pt` and the
history to `runs/gpt1/loss_history.csv`.

## Training details

- Next-token prediction: input = `tokens[:-1]`, target = `tokens[1:]`, cross-entropy
- 90/10 train/val split by position; the BPE is trained on the train split only
- Shuffled every epoch; the LR schedule steps once per optimizer step
- Adam(W), weight decay 0.01 on weights only, linear warmup then cosine to 0 (as in the paper)
- `torch.autocast` mixed precision (`--amp auto|bf16|fp16|off`), GradScaler for fp16
- Weights initialized from N(0, 0.02)

## Tokenizer note

GPT-1's BPE runs on characters inside words, with `</w>` marking the word end. Spaces are
rebuilt from those markers, so normally spaced text round-trips exactly, but unusual spacing
does not. Characters never seen in training become `<unk>`. GPT-2's byte-level BPE fixes both
problems.

## Tests

`tests/` covers:
- causality: changing a later token never changes earlier logits
- left/right padding invariance
- output shapes
- weight tying
- the parameter formula against a real model
- tokenizer round trip
- the LR schedule
- generation and top-k/top-p
- a check that the model can overfit one batch to near-zero loss

## Status

Not run yet: the test suite, the TINY training run, and recorded loss numbers and samples.
