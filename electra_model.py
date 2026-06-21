# electra_model.py
"""
ELECTRA-style (replaced token detection) pretraining objective, built on top
of the DeBERTa-v2/v3 architecture this repo already uses for plain MLM.

Reference: Clark, Luong, Le, Manning (2020) "ELECTRA: Pre-training Text
Encoders as Discriminators Rather Than Generators" - https://arxiv.org/abs/2003.10555

--------------------------------------------------------------------------
Design decisions made for this BabyLM-scale integration (flagged here since
the user asked for best judgement where the paper leaves implementation
choices open):

1. EMBEDDING SHARING. Generator and discriminator share one token-embedding
   table (`tie_embeddings=True` by default). The original paper tests three
   weight-sharing schemes and finds sharing just the token embeddings gives
   most of the benefit at no extra cost. At BabyLM's small data scale this
   matters even more, since neither model can afford to relearn embeddings
   from scratch independently.

2. GENERATOR SIZE & HEAD IMPLEMENTATION. Because embeddings are shared, the
   generator's hidden_size MUST equal the discriminator's (the shared
   embedding matrix has a single inner dimension, used both as input and as
   the output projection for the generator's MLM head). So instead of the
   paper's usual "1/4-1/2 width" generator, this makes the generator cheaper
   by reducing DEPTH (num_hidden_layers) and FFN width (intermediate_size)
   instead, leaving hidden_size untouched. Defaults: 1/4 the layers, 1/4 the
   intermediate size of the discriminator. The generator's MLM head is our
   own small module (ElectraDeepMLMHead, n_layers=1 here -- the same class
   used by ElectraHeadForMaskedLM below) built on a plain DebertaV2Model,
   rather than transformers' stock DebertaV2ForMaskedLM class. We tried the
   stock class first; it requires reaching into version-specific internals
   (a `legacy` config flag controlling which of two MLM head implementations
   gets used) to make embedding-swapping-after-construction work correctly,
   and this repo's requirements.txt only pins transformers>=4.40.0 with no
   upper bound, so we can't assume those internals are stable across
   whatever version actually ends up installed. Building the head ourselves
   means it always reads the embedding module live at forward time -- our
   own code, not dependent on transformers-internal tied-weights bookkeeping
   for correctness. ElectraForBabyLM.__init__ also runs an automatic
   self-check (_verify_generator_embedding_tie) the moment it's constructed,
   confirming empirically (not just by code inspection) that perturbing the
   shared embedding actually changes the generator's output -- if some other
   version-specific surprise breaks this assumption anyway, you'll get a
   clear AssertionError immediately at construction time rather than a
   silently undertrained model discovered only after a full training run.

3. CORRUPTION SCHEME. The generator always sees 100% [MASK] at selected
   positions (no BERT-style 80/10/10 random/keep-original substitution) --
   that scheme exists in BERT specifically to reduce train/inference
   mismatch from a [MASK] token the downstream model never otherwise sees,
   which doesn't apply here since the *discriminator* never sees [MASK]
   either way. train_mask.py forces mask_replace_prob=1.0 and
   random_replace_prob=0.0 automatically when --custom electra is set.

4. SAMPLING. Replacement tokens are drawn by multinomial sampling from the
   generator's softmax (temperature configurable, default 1.0, matching the
   paper) and detached before being shown to the discriminator -- gradients
   never flow from the discriminator into the generator through the sampled
   tokens (this is also just a consequence of categorical sampling being
   non-differentiable; no straight-through/Gumbel trick is used here, same
   as the original paper).

5. LOSS. total_loss = generator_MLM_loss + electra_lambda * discriminator_RTD_loss.
   electra_lambda defaults to 50, matching the paper -- the discriminator's
   loss is a per-token average over a binary task so is naturally much
   smaller in magnitude than the generator's per-token vocab-sized softmax
   loss; this upweights it so both models actually get a comparable signal.

6. WHAT GETS SAVED / IMPORTANT CAVEAT. Only the discriminator is the
   "real" pretrained model in ELECTRA -- it's what downstream fine-tuning
   uses. save_pretrained() therefore writes a plain DebertaV2Model checkpoint
   (no custom code needed to reload it). HOWEVER: the discriminator has no
   MLM head, so it CANNOT directly produce BLiMP-style pseudo-log-likelihood
   scores the way a normal MLM checkpoint can -- that needs predicting actual
   tokens, which only the generator does. The generator (small, but a real
   MLM) is therefore also saved, in a `generator/` subfolder, specifically so
   it's available if BabyLM's zero-shot suite needs an MLM head. If exact
   zero-shot comparability with non-ELECTRA submissions matters a lot, you
   may want to fine-tune a small MLM head on top of the frozen discriminator
   afterward instead of relying on the (much smaller, weaker) generator.
--------------------------------------------------------------------------
"""

import copy
import json
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import AutoModel, DebertaV2Config, DebertaV2Model, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import MaskedLMOutput


@dataclass
class ElectraOutput:
    loss: torch.Tensor
    logits: torch.Tensor       # generator MLM logits [B,T,V] -- kept so the
                                # existing mask-curriculum / accuracy code in
                                # train_mask.py (get_batch_accuracy, z-loss,
                                # etc.) works completely unchanged.
    gen_loss: torch.Tensor
    disc_loss: torch.Tensor
    disc_logits: torch.Tensor  # [B,T] RTD logits (pre-sigmoid)
    disc_labels: torch.Tensor  # [B,T] RTD targets, 1.0 = token was replaced
    disc_mask: torch.Tensor    # [B,T] bool, True = real (non-pad) token


class ElectraDiscriminatorHead(nn.Module):
    """Standard ELECTRA RTD head: dense -> gelu -> dense(1). (Clark et al. 2020, Sec. 3.2)"""

    def __init__(self, hidden_size):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.activation = nn.GELU()
        self.dense_prediction = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states):
        x = self.dense(hidden_states)
        x = self.activation(x)
        x = self.dense_prediction(x)
        return x.squeeze(-1)  # [B, T]


class ElectraForBabyLM(nn.Module):
    """
    Wraps a generator (small MLM) + discriminator (RTD classifier) pair so it
    drops into train_mask.py's existing training loop with minimal changes.

    Exposes a HF-model-shaped interface so the rest of train_mask.py barely
    needs to know it's not a plain AutoModelForMaskedLM:
      - forward(input_ids, attention_mask, labels) -> object with .loss, .logits
      - .save_pretrained(path)
      - .train() / .eval() / .to(dtype=..., device=...) / .parameters()  (all
        free, inherited from nn.Module)

    `labels` is expected in the same format mask_batch() already produces:
    original token id at positions selected for masking, -100 elsewhere.
    """

    def __init__(
        self,
        disc_config,
        tokenizer,
        gen_layer_divisor: int = 4,
        gen_intermediate_divisor: int = 4,
        rtd_lambda: float = 50.0,
        tie_embeddings: bool = True,
        sample_temperature: float = 1.0,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.rtd_lambda = rtd_lambda
        self.tie_embeddings = tie_embeddings
        self.sample_temperature = sample_temperature
        self.disc_config = disc_config

        # ----- discriminator: the model that actually gets used downstream -----
        self.discriminator = AutoModel.from_config(disc_config, trust_remote_code=True)
        self.disc_head = ElectraDiscriminatorHead(disc_config.hidden_size)

        # ----- generator: small MLM whose only job is to produce plausible fakes -----
        gen_config = copy.deepcopy(disc_config)
        gen_config.num_hidden_layers = max(1, disc_config.num_hidden_layers // gen_layer_divisor)
        gen_config.intermediate_size = max(64, disc_config.intermediate_size // gen_intermediate_divisor)
        self.gen_config = gen_config

        # Built from DebertaV2Model + our own ElectraDeepMLMHead (n_layers=1,
        # the standard thin single-layer MLM head shape) rather than the
        # stock AutoModelForMaskedLM/DebertaV2ForMaskedLM class. We tried the
        # stock class first, with config.legacy=False to make its head read
        # embeddings live each forward call (needed so swapping in the
        # discriminator's embedding module after construction actually takes
        # effect) -- but legacy/non-legacy is a relatively recent DeBERTa-v2
        # implementation detail, and this repo's requirements.txt only pins
        # transformers>=4.40.0 with no upper bound, so we can't be sure that
        # flag exists or behaves the same way in whatever version actually
        # gets installed. Building the head ourselves and always reading
        # embeddings live (see forward() below) sidesteps that version
        # dependency entirely -- it's our own code, not relying on any
        # particular transformers internals for correctness.
        self.generator_backbone = DebertaV2Model(gen_config)
        gen_embedding_size = getattr(gen_config, "embedding_size", gen_config.hidden_size)
        self.generator_head = ElectraDeepMLMHead(
            hidden_size=gen_config.hidden_size,
            embedding_size=gen_embedding_size,
            vocab_size=gen_config.vocab_size,
            n_layers=1,
        )

        if tie_embeddings:
            # Share token embeddings between generator and discriminator (the
            # single most impactful weight-sharing trick from the ELECTRA
            # paper). This requires gen hidden_size == disc hidden_size, which
            # holds here since we only shrink the generator's depth/FFN width,
            # never its hidden_size.
            shared_embeddings = self.discriminator.get_input_embeddings()
            self.generator_backbone.set_input_embeddings(shared_embeddings)

        if tie_embeddings:
            # Defense in depth: don't just trust that the above worked --
            # verify it empirically (object identity, and that the
            # generator's actual output numerically depends on the live
            # embedding) right now, at construction time, so any future
            # transformers-version surprise fails loudly here instead of
            # silently producing a subtly undertrained model. See
            # _verify_generator_embedding_tie's docstring.
            self._verify_generator_embedding_tie()

        mask_token_id = tokenizer.mask_token_id
        if mask_token_id is None:
            raise ValueError("Tokenizer has no mask_token_id; required for the ELECTRA generator's input.")
        self.mask_token_id = mask_token_id

    def _verify_generator_embedding_tie(self):
        """Empirically confirm embedding sharing actually took effect, rather
        than assuming it from code inspection alone. Two checks:
          1. Object identity: generator and discriminator's input embedding
             modules must be the literal same object (not just equal values).
          2. Behavioral: perturbing the shared embedding must change the
             generator's output logits. This is the check that actually
             matters -- (1) could pass while a stale code path still uses a
             cached copy of the old embedding for the *output* projection,
             which is exactly the bug this whole mechanism exists to avoid.
        Raises AssertionError with a clear message if either check fails,
        rather than silently training on an untied generator.
        """
        gen_emb = self.generator_backbone.get_input_embeddings()
        disc_emb = self.discriminator.get_input_embeddings()
        assert gen_emb.weight is disc_emb.weight, (
            "Generator and discriminator embeddings are not the same object after "
            "set_input_embeddings() -- embedding tying did not take effect."
        )

        was_training = self.generator_backbone.training
        self.generator_backbone.eval()
        device = gen_emb.weight.device
        dummy_ids = torch.randint(0, self.gen_config.vocab_size, (1, 4), device=device)
        dummy_mask = torch.ones_like(dummy_ids)
        with torch.no_grad():
            hidden = self.generator_backbone(input_ids=dummy_ids, attention_mask=dummy_mask).last_hidden_state
            logits_before = self.generator_head(hidden, self.generator_backbone.get_input_embeddings()).clone()
            disc_emb.weight.add_(1.0)  # perturb the shared embedding
            hidden2 = self.generator_backbone(input_ids=dummy_ids, attention_mask=dummy_mask).last_hidden_state
            logits_after = self.generator_head(hidden2, self.generator_backbone.get_input_embeddings())
            disc_emb.weight.add_(-1.0)  # undo the perturbation
        if was_training:
            self.generator_backbone.train()
        assert not torch.allclose(logits_before, logits_after), (
            "Generator output did not change when the shared embedding was perturbed -- "
            "embedding tying is not actually affecting the generator's output projection. "
            "This would silently defeat embedding sharing without raising any other error, "
            "so failing loudly here instead."
        )

    # ---- HF-model-shaped convenience methods ----

    def save_pretrained(self, save_path):
        os.makedirs(save_path, exist_ok=True)

        # The discriminator is the deliverable: a plain DebertaV2Model,
        # loadable downstream with AutoModel.from_pretrained, no custom code.
        self.discriminator.save_pretrained(save_path)
        torch.save(self.disc_head.state_dict(), os.path.join(save_path, "disc_head.pt"))

        # Keep the generator too, in case it's ever useful for debugging or
        # resuming (it's just a plain DebertaV2Model backbone here, not a
        # full MLM -- the custom ElectraDeepMLMHead on top is saved
        # separately, since it's our own module rather than something
        # AutoModelForMaskedLM.save_pretrained knows how to serialize).
        gen_path = os.path.join(save_path, "generator")
        os.makedirs(gen_path, exist_ok=True)
        self.generator_backbone.save_pretrained(gen_path)
        torch.save(self.generator_head.state_dict(), os.path.join(gen_path, "generator_head.pt"))

        with open(os.path.join(save_path, "electra_meta.json"), "w") as f:
            json.dump(
                {
                    "rtd_lambda": self.rtd_lambda,
                    "tie_embeddings": self.tie_embeddings,
                    "sample_temperature": self.sample_temperature,
                    "gen_num_hidden_layers": self.gen_config.num_hidden_layers,
                    "gen_intermediate_size": self.gen_config.intermediate_size,
                    "note": "discriminator/ (this dir) has no MLM head. generator/ is a plain "
                            "DebertaV2Model backbone (generator_head.pt holds the small MLM head's "
                            "weights separately, an ElectraDeepMLMHead -- see score_blimp.py if you "
                            "need to reload it).",
                },
                f,
                indent=2,
            )

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if labels is None:
            raise ValueError(
                "ElectraForBabyLM requires `labels` from mask_batch() "
                "(original token id at masked positions, -100 elsewhere)."
            )

        mask_positions = labels.ne(-100)  # True where a token was selected for masking

        # Recover the clean, pre-corruption sequence. This works regardless of
        # what mask_batch put at those positions ([MASK] / random / kept
        # original), because `labels` always holds the true original id there.
        original_ids = torch.where(mask_positions, labels, input_ids)

        # ----- generator forward pass: predict the masked-out tokens -----
        gen_input_ids = torch.where(
            mask_positions, torch.full_like(input_ids, self.mask_token_id), original_ids
        )
        gen_hidden = self.generator_backbone(input_ids=gen_input_ids, attention_mask=attention_mask).last_hidden_state
        gen_logits = self.generator_head(gen_hidden, self.generator_backbone.get_input_embeddings())  # [B,T,V]
        if mask_positions.any():
            gen_loss = nn.functional.cross_entropy(
                gen_logits.view(-1, gen_logits.size(-1)), labels.view(-1), ignore_index=-100
            )
        else:
            # cross_entropy with ignore_index averages over the non-ignored
            # elements; if a batch happens to have zero masked positions
            # (possible, if rare, with small batches/low mlm_prob), that
            # average is 0/0 = NaN, which would silently poison the whole
            # training run from there on. `* 0.0` keeps this connected to
            # the autograd graph (so .backward() still works normally) while
            # contributing exactly zero loss and zero gradient.
            gen_loss = gen_logits.sum() * 0.0

        # ----- sample replacement tokens (no gradient back into generator) -----
        # Two memory optimizations on top of the naive softmax+multinomial
        # approach over the full [B,T,V] tensor:
        #   1. Only the masked positions ever get used below (everything else
        #      is discarded by the scatter-back) -- so gather just those rows
        #      via boolean indexing first. With mlm_prob around 0.15-0.4,
        #      this alone cuts the tensor size by roughly 60-85%.
        #   2. torch.multinomial needs an internal O(V)-per-row workspace
        #      (effectively a second same-sized buffer) to build its sampling
        #      CDF. The Gumbel-max trick -- argmax(logits + Gumbel noise) --
        #      is mathematically equivalent for categorical sampling but is
        #      just an elementwise add + reduction, with no such extra
        #      buffer. This is also what most real ELECTRA implementations
        #      use, for the same reason.
        # Combined, peak memory for this step drops by roughly an order of
        # magnitude relative to the original full-tensor multinomial version.
        with torch.no_grad():
            masked_logits = gen_logits[mask_positions]  # [N, V], N = mask_positions.sum()
            sampled_at_masked = torch.empty(masked_logits.size(0), dtype=torch.long, device=gen_logits.device)
            if masked_logits.numel() > 0:
                scaled = masked_logits.float() / max(self.sample_temperature, 1e-4)
                u = torch.rand_like(scaled).clamp_(min=1e-20, max=1.0)
                gumbel_noise = -torch.log(-torch.log(u))
                sampled_at_masked = torch.argmax(scaled + gumbel_noise, dim=-1)

            sampled = original_ids.clone()
            sampled[mask_positions] = sampled_at_masked

        # ----- build the discriminator's corrupted input -----
        disc_input_ids = sampled  # already equals original_ids except at mask_positions
        replaced = mask_positions & sampled.ne(original_ids)
        disc_labels = replaced.float()

        disc_base_outputs = self.discriminator(input_ids=disc_input_ids, attention_mask=attention_mask)
        hidden_states = disc_base_outputs.last_hidden_state
        disc_logits = self.disc_head(hidden_states)  # [B,T]

        if attention_mask is not None:
            valid = attention_mask.bool()
        else:
            valid = torch.ones_like(disc_labels, dtype=torch.bool)

        bce = nn.functional.binary_cross_entropy_with_logits(
            disc_logits.float(), disc_labels, reduction="none"
        )
        disc_loss = (bce * valid.float()).sum() / valid.float().sum().clamp(min=1.0)

        total_loss = gen_loss + self.rtd_lambda * disc_loss

        return ElectraOutput(
            loss=total_loss,
            logits=gen_logits,
            gen_loss=gen_loss.detach(),
            disc_loss=disc_loss.detach(),
            disc_logits=disc_logits.detach(),
            disc_labels=disc_labels.detach(),
            disc_mask=valid,
        )


def rtd_stats(disc_logits, disc_labels, valid_mask):
    """Accuracy/precision/recall/F1 for the discriminator's replaced-token-detection task."""
    with torch.no_grad():
        preds = disc_logits > 0
        labels = disc_labels.bool()
        valid = valid_mask.bool()

        valid_n = valid.sum().clamp(min=1).item()
        correct = ((preds == labels) & valid).sum().item()
        tp = (preds & labels & valid).sum().item()
        fp = (preds & ~labels & valid).sum().item()
        fn = (~preds & labels & valid).sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        replaced_rate = labels[valid].float().mean().item() if valid_n > 0 else 0.0

    return {
        "rtd_acc": 100 * correct / valid_n,
        "rtd_precision": precision,
        "rtd_recall": recall,
        "rtd_f1": f1,
        "rtd_replaced_rate": replaced_rate,
    }


# ==========================================================================
# Stage-2: a deeper, partially-unfrozen MLM head on top of a trained ELECTRA
# discriminator (referred to as "Approach B" / --custom electra_head in
# train_mask.py).
#
# This is a *separate, additive* step that happens after --custom electra
# pretraining, not a replacement for it: the discriminator checkpoint that
# --custom electra produces is left completely untouched on disk and remains
# the right artifact for fine-tuning tasks (GLUE-style), exactly as in
# standard ELECTRA. This module only matters for zero-shot tasks (BLiMP-style
# pseudo-log-likelihood), where you need an actual MLM head, which the raw
# discriminator doesn't have.
#
# Registered as a proper HF auto-class (the same trust_remote_code pattern
# already used by this repo's nhot/lora variants -- see register_model.py)
# rather than reusing transformers' stock DebertaV2ForMaskedLM, because two
# refinements requested here don't fit that stock class:
#
#   1. A deeper head (--electra_head_layers). The stock DeBERTa MLM head is a
#      single dense->activation->LayerNorm step before projecting into
#      (tied) embedding space -- a thin bridge for recovering MLM-relevant
#      structure from representations that were never trained for it. This
#      is a known limitation of *linear* probes specifically: signal can be
#      genuinely present without being linearly accessible. head_n_layers=1
#      reproduces the stock single-layer behavior exactly; >1 stacks
#      additional dense+activation+LayerNorm blocks first.
#
#   2. Partial backbone unfreezing (--electra_unfreeze_layers). A fully
#      frozen backbone is the cheapest, safest option, but the
#      discriminator's very top layers are the most specialized for the
#      binary RTD decision specifically -- they may have partially traded
#      away "what word is this" information in service of sharpening that
#      boundary. Letting the top few transformer layers adapt gives the
#      model room to repurpose that capacity for MLM while still reusing
#      (and not paying training cost for) everything below. Token embeddings
#      stay frozen regardless of this setting -- they're still the part
#      doing the most parameter-count "work" via the tied output
#      projection, and are the part most worth not re-learning from scratch
#      at BabyLM's limited data scale.
# ==========================================================================


class ElectraHeadConfig(PretrainedConfig):
    """Config for ElectraHeadForMaskedLM. Stores the wrapped discriminator's
    own DebertaV2Config (as a plain dict, so config.json round-trips
    correctly) plus the new head's settings."""

    model_type = "electra-head-mlm"

    def __init__(self, discriminator_config=None, vocab_size=128100, head_n_layers=1, head_dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.discriminator_config = discriminator_config or {}
        self.vocab_size = vocab_size
        self.head_n_layers = head_n_layers
        self.head_dropout = head_dropout


class ElectraDeepMLMHead(nn.Module):
    """An n_layers-deep transform (dense -> activation -> LayerNorm[ -> dropout
    between blocks]) followed by a tied-embedding output projection + a
    trainable per-token bias. n_layers=1 reproduces the standard BERT/DeBERTa
    MLM head shape exactly."""

    def __init__(self, hidden_size, embedding_size, vocab_size, n_layers=1, dropout=0.1, layer_norm_eps=1e-7):
        super().__init__()
        blocks = []
        in_dim = hidden_size
        for i in range(n_layers):
            out_dim = embedding_size if i == n_layers - 1 else hidden_size
            blocks.append(nn.Linear(in_dim, out_dim))
            blocks.append(nn.GELU())
            blocks.append(nn.LayerNorm(out_dim, eps=layer_norm_eps))
            if i < n_layers - 1:
                blocks.append(nn.Dropout(dropout))  # not right before the final projection
            in_dim = out_dim
        self.transform = nn.Sequential(*blocks)
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, hidden_states, word_embeddings):
        x = self.transform(hidden_states)
        return torch.matmul(x, word_embeddings.weight.t()) + self.bias


class ElectraHeadForMaskedLM(PreTrainedModel):
    """A discriminator backbone (by default mostly frozen) plus a fresh,
    tied-embedding MLM head on top. See the module-level comment above this
    class for the full rationale. Produces real P(token | context), so it's
    directly usable for standard pseudo-log-likelihood scoring
    (score_blimp.py --scoring_mode mlm) or the official harness's --model
    hf-mlm backend.
    """

    config_class = ElectraHeadConfig
    base_model_prefix = "discriminator"

    def __init__(self, config):
        super().__init__(config)
        deberta_config = DebertaV2Config(**config.discriminator_config)
        self.discriminator = DebertaV2Model(deberta_config)
        embedding_size = getattr(deberta_config, "embedding_size", deberta_config.hidden_size)
        self.mlm_head = ElectraDeepMLMHead(
            hidden_size=deberta_config.hidden_size,
            embedding_size=embedding_size,
            vocab_size=deberta_config.vocab_size,
            n_layers=config.head_n_layers,
            dropout=config.head_dropout,
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.discriminator.get_input_embeddings()

    def set_input_embeddings(self, new_embeddings):
        self.discriminator.set_input_embeddings(new_embeddings)

    def load_discriminator_backbone(self, discriminator_path, unfreeze_layers=0, freeze=True):
        """Replace self.discriminator's (freshly-initialized, placeholder)
        weights with a previously-trained --custom electra checkpoint. This
        only ever *reads* discriminator_path -- the original checkpoint on
        disk is left completely untouched, so it remains independently usable
        for fine-tuning tasks regardless of what happens here.

        With freeze=True (default): every discriminator parameter is frozen
        except the top `unfreeze_layers` transformer blocks (0 = fully
        frozen / pure linear probing). Token embeddings are always frozen
        when freeze=True, regardless of unfreeze_layers.
        """
        pretrained = AutoModel.from_pretrained(discriminator_path, trust_remote_code=True)
        self.discriminator = pretrained

        if freeze:
            for p in self.discriminator.parameters():
                p.requires_grad = False
            if unfreeze_layers > 0:
                # DebertaV2Model -> DebertaV2Encoder -> .layer is a ModuleList
                # of transformer blocks. Embeddings and the encoder's shared
                # relative-position machinery (rel_embeddings etc.) stay
                # frozen regardless -- only the top `unfreeze_layers`
                # transformer blocks are released.
                top_layers = self.discriminator.encoder.layer[-unfreeze_layers:]
                for layer in top_layers:
                    for p in layer.parameters():
                        p.requires_grad = True

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        outputs = self.discriminator(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        logits = self.mlm_head(hidden_states, self.discriminator.get_input_embeddings())

        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100
            )
        return MaskedLMOutput(loss=loss, logits=logits)
