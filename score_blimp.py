# score_blimp.py
"""
Zero-shot BLiMP-style minimal-pair scoring, with two scoring modes selected
via --scoring_mode so you can directly compare them on the same data:

  --scoring_mode mlm   Standard pseudo-log-likelihood (PLL) scoring (Salazar
                        et al. 2020): mask each token one at a time, sum
                        log P(true_token | rest of sentence). This is the
                        same methodology the official BabyLM evaluation
                        harness uses for its "mlm" architecture backend.
                        Works on ANY AutoModelForMaskedLM checkpoint: your
                        plain (non-ELECTRA) baseline, or the output of
                        `train_mask.py --custom electra_head`.

  --scoring_mode rtd    "Realness score" scoring straight from an ELECTRA
                        discriminator's replaced-token-detection head -- no
                        MLM head needed, no extra training needed. Works
                        directly on a `train_mask.py --custom electra`
                        checkpoint (needs the disc_head.pt file
                        ElectraForBabyLM.save_pretrained writes alongside the
                        discriminator). There's published precedent for this
                        (e.g. PF-ELECTRA / "Pre-trained Token-replaced
                        Detection Model as Few-shot Learner"), but it isn't
                        the official harness's methodology and its
                        sensitivity to BLiMP's specific minimal-pair
                        phenomena (vs. the generator-substitution style of
                        "fakeness" the discriminator was actually trained to
                        detect) is an open question worth checking against
                        --scoring_mode mlm rather than assuming.

--------------------------------------------------------------------------
DATA FORMAT: this script expects JSONL files where each line is a minimal
pair with two sentence fields (default keys: "sentence_good" / "sentence_bad",
the standard BLiMP schema used by the nyu-mll/blimp dataset). Point
--data_path at either a single JSONL file or a directory of them (one file
per phenomenon, the usual BLiMP layout) -- accuracy is reported overall and
per-file.

IMPORTANT: I could not directly verify the BabyLM 2026 evaluation harness's
exact internal field names from this environment (its zero-shot data loader
lives in evaluation_pipeline/sentence_zero_shot/ in the babylm/evaluation-
pipeline-2025 repo, which I didn't have file-level access to inspect). If
your downloaded evaluation_data files use different field names, override
them with --good_field / --bad_field rather than assuming this script
matches out of the box -- it'll raise a clear error telling you which keys
it actually found if the defaults don't match.
--------------------------------------------------------------------------

Usage:

  python score_blimp.py --model_path <checkpoint dir> --scoring_mode {mlm,rtd} \
      --data_path <jsonl file or directory> [--output_path results.json]
"""

import argparse
import glob
import json
import os

import torch
from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM, DebertaV2Tokenizer

from electra_model import ElectraDiscriminatorHead


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_path", type=str, required=True,
                   help="Checkpoint directory. For --scoring_mode mlm: any AutoModelForMaskedLM "
                        "checkpoint (works with trust_remote_code, e.g. an electra_head checkpoint). "
                        "For --scoring_mode rtd: a --custom electra discriminator checkpoint (must "
                        "contain disc_head.pt, written automatically by ElectraForBabyLM.save_pretrained).")
    p.add_argument("--tokenizer", type=str, default=None,
                   help="Tokenizer path. Defaults to --model_path (checkpoints saved by "
                        "train_mask.py bundle their own tokenizer files).")
    p.add_argument("--scoring_mode", type=str, required=True, choices=["mlm", "rtd"],
                   help="mlm = standard pseudo-log-likelihood scoring (needs a real MLM head). "
                        "rtd = ELECTRA discriminator realness-score scoring (no MLM head needed).")
    p.add_argument("--data_path", type=str, required=True,
                   help="A single BLiMP-style JSONL file, or a directory of them (one per phenomenon).")
    p.add_argument("--good_field", type=str, default="sentence_good")
    p.add_argument("--bad_field", type=str, default="sentence_bad")
    p.add_argument("--aggregation", type=str, default="mean", choices=["mean", "sum", "min"],
                   help="How to combine per-token scores into a sentence score. Only used for "
                        "--scoring_mode rtd (mlm scoring sums log-probs by definition, the standard "
                        "PLL formula). 'mean' is length-normalized (default, safest starting point). "
                        "'min' uses the single most-suspicious token's score -- potentially more "
                        "sensitive to BLiMP's typically localized violations; worth comparing.")
    p.add_argument("--lower", action="store_true", help="Lowercase input text (match your training setup).")
    p.add_argument("--batch_size", type=int, default=16, help="Sentences per forward pass for --scoring_mode rtd.")
    p.add_argument("--max_mask_rows", type=int, default=64,
                   help="Max rows per forward pass when computing PLL for --scoring_mode mlm (one row "
                        "per masked position); longer sentences are chunked into multiple passes.")
    p.add_argument("--max_examples", type=int, default=None,
                   help="Cap examples per file, for a quick pass (mirrors the official harness's "
                        "fast-eval concept).")
    p.add_argument("--output_path", type=str, default=None, help="Where to write a JSON results file.")
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_pairs(data_path, good_field, bad_field, max_examples):
    if os.path.isdir(data_path):
        files = sorted(glob.glob(os.path.join(data_path, "*.jsonl")) + glob.glob(os.path.join(data_path, "*.json")))
        if not files:
            raise FileNotFoundError(f"No .jsonl/.json files found under {data_path}")
    else:
        files = [data_path]

    pairs_by_file = {}
    for f in files:
        phenomenon = os.path.splitext(os.path.basename(f))[0]
        rows = []
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                ex = json.loads(line)
                if good_field not in ex or bad_field not in ex:
                    raise KeyError(
                        f"{f}: expected fields '{good_field}'/'{bad_field}' not found in example "
                        f"(found keys: {list(ex.keys())}). Pass --good_field/--bad_field to match "
                        f"your data's actual schema."
                    )
                rows.append((ex[good_field], ex[bad_field]))
                if max_examples is not None and len(rows) >= max_examples:
                    break
        pairs_by_file[phenomenon] = rows
    return pairs_by_file


@torch.no_grad()
def score_sentence_mlm(model, tokenizer, sentence, device, max_mask_rows):
    """Pseudo-log-likelihood (Salazar et al. 2020): sum of log P(token_i | context)
    over every non-special token position, each computed by masking that one position."""
    input_ids = tokenizer.encode(sentence)
    special = set(tokenizer.all_special_ids)
    maskable = [i for i, t in enumerate(input_ids) if t not in special]
    if not maskable:
        return 0.0

    device_type = device.split(":")[0]
    total_logprob = 0.0
    for chunk_start in range(0, len(maskable), max_mask_rows):
        chunk = maskable[chunk_start: chunk_start + max_mask_rows]
        rows = []
        for pos in chunk:
            row = list(input_ids)
            row[pos] = tokenizer.mask_token_id
            rows.append(row)
        batch = torch.tensor(rows, dtype=torch.long, device=device)
        attention_mask = torch.ones_like(batch)
        with torch.autocast(dtype=torch.bfloat16, device_type=device_type):
            logits = model(input_ids=batch, attention_mask=attention_mask).logits  # [rows, T, V]
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        for row_idx, pos in enumerate(chunk):
            true_token = input_ids[pos]
            total_logprob += log_probs[row_idx, pos, true_token].item()
    return total_logprob


@torch.no_grad()
def score_batch_rtd(discriminator, disc_head, tokenizer, sentences, device, aggregation):
    """Aggregate per-token RTD "fakeness" logits into one realness score per sentence
    (sign-flipped so higher = more real, matching the direction BLiMP wants)."""
    enc = tokenizer(sentences, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    special_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for sid in tokenizer.all_special_ids:
        special_mask |= (input_ids == sid)
    valid = attention_mask.bool() & ~special_mask

    device_type = device.split(":")[0]
    with torch.autocast(dtype=torch.bfloat16, device_type=device_type):
        hidden = discriminator(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        fake_logits = disc_head(hidden)  # [B, T], higher = more confidently "fake"

    real_scores = -fake_logits.float()  # flip sign: higher = more "real"

    scores = []
    for i in range(real_scores.size(0)):
        row = real_scores[i][valid[i]]
        if row.numel() == 0:
            scores.append(0.0)
        elif aggregation == "mean":
            scores.append(row.mean().item())
        elif aggregation == "sum":
            scores.append(row.sum().item())
        else:  # min
            scores.append(row.min().item())
    return scores


def main():
    args = parse_args()
    device = args.device
    tokenizer_path = args.tokenizer or args.model_path
    tokenizer = DebertaV2Tokenizer.from_pretrained(tokenizer_path, do_lower_case=args.lower)

    if args.scoring_mode == "mlm":
        model = AutoModelForMaskedLM.from_pretrained(args.model_path, trust_remote_code=True)
        model = model.to(dtype=torch.bfloat16, device=device)
        model.eval()
        discriminator = disc_head = None
    else:
        discriminator = AutoModel.from_pretrained(args.model_path, trust_remote_code=True)
        config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
        disc_head = ElectraDiscriminatorHead(config.hidden_size)
        head_path = os.path.join(args.model_path, "disc_head.pt")
        if not os.path.exists(head_path):
            raise FileNotFoundError(
                f"{head_path} not found. --scoring_mode rtd needs a checkpoint produced by "
                f"`train_mask.py --custom electra` (ElectraForBabyLM.save_pretrained writes "
                f"disc_head.pt alongside the discriminator)."
            )
        disc_head.load_state_dict(torch.load(head_path, map_location="cpu"))
        discriminator = discriminator.to(dtype=torch.bfloat16, device=device)
        disc_head = disc_head.to(dtype=torch.bfloat16, device=device)
        discriminator.eval()
        disc_head.eval()
        model = None

    pairs_by_file = load_pairs(args.data_path, args.good_field, args.bad_field, args.max_examples)

    results = {}
    total_correct, total_n = 0, 0
    for phenomenon, rows in pairs_by_file.items():
        if not rows:
            continue
        correct = 0

        if args.scoring_mode == "mlm":
            for good, bad in rows:
                good_score = score_sentence_mlm(model, tokenizer, good, device, args.max_mask_rows)
                bad_score = score_sentence_mlm(model, tokenizer, bad, device, args.max_mask_rows)
                correct += int(good_score > bad_score)
        else:
            pairs_per_batch = max(1, args.batch_size // 2)
            for batch_start in range(0, len(rows), pairs_per_batch):
                batch_rows = rows[batch_start: batch_start + pairs_per_batch]
                sentences = [s for pair in batch_rows for s in pair]  # good, bad, good, bad, ...
                scores = score_batch_rtd(discriminator, disc_head, tokenizer, sentences, device, args.aggregation)
                for i in range(len(batch_rows)):
                    good_score, bad_score = scores[2 * i], scores[2 * i + 1]
                    correct += int(good_score > bad_score)

        n = len(rows)
        acc = 100 * correct / n
        results[phenomenon] = {"accuracy": acc, "n": n}
        print(f"{phenomenon}: {acc:.2f}  (n={n})", flush=True)
        total_correct += correct
        total_n += n

    overall_acc = 100 * total_correct / total_n if total_n else 0.0
    agg_note = f", agg={args.aggregation}" if args.scoring_mode == "rtd" else ""
    print(f"\nOVERALL ({args.scoring_mode}{agg_note}): {overall_acc:.2f}  (n={total_n})", flush=True)
    results["__overall__"] = {"accuracy": overall_acc, "n": total_n, "scoring_mode": args.scoring_mode}

    if args.output_path:
        out_dir = os.path.dirname(args.output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Wrote results to {args.output_path}", flush=True)


if __name__ == "__main__":
    main()
