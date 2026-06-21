# BabyLM25

This repo contains our code for reproducing our [BabyLM2025 submission](https://aclanthology.org/2025.babylm-main.31/).
You can find our trained models here: https://huggingface.co/collections/leukas/babylm-2025-68a74f07d8570c914c69e4be

## Training
To train our hard_decay model, for example, run:
```bash
python train_mask.py --train_data data/bb24.train --valid_data data/bb25_small.dev --tokenizer tokenizers/bb24.model --output_path models/test_model/ --mask_update_steps 200 --logging_steps 200 --intermediate_size 1280 --hidden_size 384 --max_seq_len 0:64,5:256 --lamb --all_checkpoints --mlm_prob 0.4 --mask_decay 0.25 --seed 0
```

All flags are explained here:
```
--train_data            Path to the training data file.
--valid_data            Path to the validation data file.
--max_seq_len           Maximum sequence length. Can be a single number (e.g. 64) or depending on epoch (e.g. 0:64,5:128).
--model_path            Model path. Defaults to microsoft/deberta-v3-base.
--output_path           Output directory for model checkpoints and logs.
--tokenizer             Tokenizer path or name. If not specified, uses the model’s default tokenizer.
--batch_size            Batch size. Default: 256
--grad_acc              Gradient accumulation steps. Default: 1
--lr                    Learning rate. Default: 0.007
--epochs                Number of training epochs. Default: 10
--cpus                  Number of CPU workers for data loading. Default: 64
--logging_steps         Log training metrics every N steps. Default: 100
--eval_steps            Run evaluation every N steps. Default: 1000
--save_steps            Save a checkpoint every N steps. Default: 1000
--all_checkpoints       Save and evaluate model at multiple checkpoints (1/10/100M words) according to BabyLM requirements. Overrides eval_steps and save_steps.
--log_mlm_probs         Log masked language model probabilities for analysis.
--mask_update_steps     Steps between dynamic mask updates. Default: 100
--first_mask_update     Do not perform a mask update before this global step. Default: 0
--hidden_size           Hidden size of the model. Default: 768
--intermediate_size     Intermediate size of the feedforward layers. Default: 3072
--dropout               Dropout probability. Default: 0.1
--weight_decay          Weight decay for optimizer. Default: 0.01
--mlm_prob              Probability of masking a token for MLM. Default: 0.15
--mask_replace_prob     Probability of replacing a masked token with [MASK]. Default: 0.8
--random_replace_prob   Probability of replacing a masked token with a random token. Default: 0.1
--seed                  Random seed. Default: 0
--pretrained            Load pretrained model weights.
--eval_only             Run evaluation only, without training.
--debug                 Activate debug mode.
--wandb                 Report metrics to Weights & Biases.
--regular_mlm           Use standard masked language modeling objective.
--custom                Path or identifier for a custom model.
--lamb                  Use LAMB optimizer instead of AdamW.
--lower                 Lowercase all input text.
--soft                  Use soft masking strategy.
--flops                 Compute FLOPs during training.
--mask_decay            Mask decay rate. For example, 0.1 decays masking probability linearly by 0.1 over training.
--electra_lambda        Weight on the discriminator's RTD loss when `--custom electra` is used. Default: 50.
--electra_gen_layer_divisor         Generator depth = discriminator num_hidden_layers // this value. Default: 4.
--electra_gen_intermediate_divisor  Generator FFN width = discriminator intermediate_size // this value. Default: 4.
--electra_no_tie_embeddings         Disable token-embedding sharing between generator and discriminator.
--electra_sample_temperature        Temperature for sampling replacement tokens from the generator. Default: 1.0.
```

## ELECTRA pretraining

Pass `--custom electra` to replace the standard MLM objective with ELECTRA-style
replaced-token-detection (Clark et al. 2020): a small generator proposes
replacement tokens for masked positions, and the main (discriminator) model is
trained to detect which tokens were replaced, rather than to reconstruct the
originals directly. This tends to be considerably more sample-efficient than
plain MLM, which is attractive at BabyLM's restricted data scale.

```bash
python train_mask.py --train_data data/bb24.train --valid_data data/bb25_small.dev \
    --tokenizer tokenizers/bb24.model --output_path models/electra_model/ \
    --custom electra --intermediate_size 1280 --hidden_size 384 \
    --max_seq_len 0:64,5:256 --lamb --all_checkpoints --mlm_prob 0.4 --mask_decay 0.25 --seed 0
```

Notes:
- The discriminator (the model actually used downstream) is saved directly in
  each `checkpoint-N/` directory as a plain `DebertaV2Model`, loadable with
  `AutoModel.from_pretrained` -- no custom code needed.
- **The discriminator has no MLM head**, so it can't directly produce
  BLiMP-style pseudo-log-likelihood zero-shot scores the way a normal MLM
  checkpoint can. See "Zero-shot scoring options" below for two ways to deal
  with this.
- `--mask_replace_prob` / `--random_replace_prob` are forced to `1.0` / `0.0`
  automatically when `--custom electra` is set (the generator needs to see
  100% `[MASK]` at selected positions; the BERT 80/10/10 scheme doesn't apply
  to this setup). You'll see a one-line notice printed if you'd set them to
  something else.
- Resuming an ELECTRA run from a checkpoint with `--pretrained` isn't
  implemented yet.

## Zero-shot scoring options for ELECTRA

The discriminator has no MLM head, so it can't do BLiMP-style pseudo-log-
likelihood scoring directly. Two ways to get zero-shot numbers anyway,
both usable through `score_blimp.py` (see below) so you can compare them
directly:

**1. RTD-realness scoring (no extra training).** Score sentences using the
discriminator's existing real/fake head as-is -- aggregate its per-token
"realness" logits into a sentence-level score. Costs nothing, but is an
unconventional scoring methodology (not supported by the official harness)
and its sensitivity to BLiMP's specific minimal-pair phenomena is an open
question.

**2. Train a small MLM head on top of the discriminator (`--custom
electra_head`).** Loads a previously-trained discriminator checkpoint and
trains a fresh MLM head on top of it, producing a model with real
`P(token | context)` outputs -- directly scoreable with standard
pseudo-log-likelihood, the same methodology every other (non-ELECTRA)
submission uses.

```bash
python train_mask.py --train_data data/bb24.train --valid_data data/bb25_small.dev \
    --tokenizer tokenizers/bb24.model --output_path models/electra_head_model/ \
    --custom electra_head --electra_discriminator_path models/electra_model/checkpoint-XXXX \
    --electra_unfreeze_layers 2 --electra_head_layers 2 \
    --lr 0.0005 --epochs 1
```

This is a **separate, additive step**: `--electra_discriminator_path` is only
ever *read*, never modified, so that checkpoint remains fully usable on its
own for fine-tuning tasks (GLUE-style) -- the standard ELECTRA downstream use
case -- whether or not you ever run this. Run `--custom electra` once, then
optionally `--custom electra_head` afterward for zero-shot; you don't have to
choose between them.

Two knobs control how much capacity the new head gets, both worth trying a
few values of and comparing:
- `--electra_unfreeze_layers N` (default 2): unfreezes the discriminator's
  top N transformer layers instead of keeping the whole backbone frozen. The
  top layers are the most specialized for the binary real/fake decision
  specifically, so letting them adapt can free up capacity for MLM at the
  cost of training more parameters. `0` = pure linear probing (fully frozen).
- `--electra_head_layers N` (default 2): depth of the new MLM head's
  transform before the tied-embedding output projection. `1` reproduces the
  standard, thin single-layer DeBERTa MLM head; deeper gives the head more
  room to recombine the backbone's representations non-linearly (a known
  limitation of *linear* probes: signal can be present without being
  linearly accessible).

This produces a custom architecture (`ElectraHeadForMaskedLM` in
`electra_model.py`), registered the same `trust_remote_code` way this repo's
existing `nhot`/`lora` variants are (see `register_model.py`) -- reload it
with `AutoModelForMaskedLM.from_pretrained(path, trust_remote_code=True)`.

## score_blimp.py: comparing scoring methods head to head

`score_blimp.py` runs BLiMP-style minimal-pair scoring with a `--scoring_mode`
flag so you can directly compare the two zero-shot options above (and your
plain MLM baseline) on the same data:

```bash
# Option 1: RTD-realness scoring straight off a --custom electra checkpoint
python score_blimp.py --model_path models/electra_model/checkpoint-XXXX \
    --scoring_mode rtd --data_path evaluation_data/blimp_filtered --aggregation mean

# Option 2: standard PLL scoring on the electra_head checkpoint
python score_blimp.py --model_path models/electra_head_model/checkpoint-XXXX \
    --scoring_mode mlm --data_path evaluation_data/blimp_filtered

# For comparison: standard PLL scoring on your plain (non-ELECTRA) baseline
python score_blimp.py --model_path models/test_model/checkpoint-XXXX \
    --scoring_mode mlm --data_path evaluation_data/blimp_filtered
```

See the docstring at the top of `score_blimp.py` for the data format it
expects (JSONL minimal pairs, configurable field names via `--good_field`/
`--bad_field`) -- I couldn't directly verify the BabyLM 2026 harness's exact
internal schema from this environment, so double check it against your
actual downloaded `evaluation_data` files and adjust the flags if needed.
