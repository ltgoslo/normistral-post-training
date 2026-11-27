#!/usr/bin/env python3
"""Training recipe for the NorMistral fluency scorer, https://huggingface.co/ltg/normistral-11b-fluency-score

The scorer is NorMistral-11B (ltg/normistral-11b-warm) fine-tuned as a single-logit sequence
classifier that ranks fluent Norwegian text above degraded versions of the same text.  This file
holds the three steps that produced the released checkpoint:

  assemble   join sentence pairs into short "documents" with light formatting noise;
  train      fine-tune one seed with a pairwise ranking loss (run for the seeds 3456, 56802 and 2025);
  soup       average the three fine-tuned checkpoints in weight space.

Data
----
Every example is a pair (good, bad) of texts that differ in fluency.  The sentence pairs come from:
  * learner-text corrections: Norwegian learner sentences and their corrections (ASK / NoCoLA);
    when a sentence has several annotated errors, subsets of them are combined into additional
    erroneous variants;
  * round-trip machine translation: sentences from NoReC reviews, the Norwegian UD treebanks
    (Bokmaal and Nynorsk) and NorQuAD questions, translated to English and back with sampling, by
    nine MT systems (OPUS-MT tc-bible-big-mul-mul, gem-en/en-gem, mul-en/en-mul and gem-gem,
    NLLB-200 600M and 1.3B, SMaLL-100, M2M-100 418M and 1.2B);
  * language swaps: NoReC sentences machine-translated into Danish, Swedish, German or English and
    kept in that language as the "bad" side.
`assemble` concatenates random groups of sentence pairs (geometric group size, p = 0.3) into
documents, keeps the good sentence on the bad side for 10% of the sentences, and rarely upper-cases,
wraps in Markdown emphasis or prefixes a heading.  The held-out set is the NoCoLA zero-shot pairs
that do not occur in the training data; the released model ranks 95.4% of them correctly.

Input files are JSON lines with either {"good": ..., "bad": ...} or
{"source": <erroneous text>, "correction": <corrected text>}.

Recipe
------
  model        ltg/normistral-11b-warm as MistralForSequenceClassification with one label,
               zero-initialised score head, bf16 compute
  prompt       "Skriv om foelgende tekst slik at den blir grammatisk korrekt:\n{source}\n\nKorreksjon:\n{target}"
               (see PROMPT below for the exact spelling); target is the text being scored and source
               is, per pair at random, the good text, the bad text or the target itself
  attention    fully bidirectional: an all-zeros 4D attention mask replaces the causal mask
  loss         label-smoothed pairwise logistic loss  -[(1-e) log s(g-b) + e log s(b-g)],  e = 0.1
  optimiser    Adam, constant learning rate 5e-5 (no warm-up or decay), betas (0.9, 0.999),
               eps 1e-8, no weight decay, no gradient clipping
  batch        128 pairs per step, one epoch over ~39.6k document pairs (~309 steps), up to 2048 tokens
  seeds        3456, 56802 and 2025, averaged with `soup`
  hardware     8 LUMI-G nodes (64 AMD MI250X GCDs) per seed

Two details of the original run are kept here although the released model is *not* used that way
(see the model card): every training sequence ends with the special token id 5 ("<reward>" in the
released tokenizer, "<special_0>" in the public base tokenizer), and the final RMSNorm is applied a
second time to the pooled hidden state before the score head.  The released model is used without
the extra token and with the standard sequence-classification head, and the held-out evaluation in
`train` uses that released format so that its accuracy is comparable with the model card.  Pass
--released-format to train in the released format directly.

The original run used tensor parallelism x data parallelism with bf16 weights and Kahan-summed
updates.  This rewrite uses PyTorch FSDP2 (fully_shard) with fp32 master weights and bf16 compute,
which is simpler and at least as accurate.  Requires torch >= 2.6 and transformers >= 4.48.

Usage
-----
  python train_fluency_scorer.py assemble --cluster bokmaal_*.jsonl --cluster nynorsk_*.jsonl \\
      --cluster language_swaps.jsonl --output data/train_pairs.jsonl
  torchrun --nnodes 8 --nproc-per-node 8 train_fluency_scorer.py train \\
      --train-data data/train_pairs.jsonl --validation-data data/heldout.jsonl \\
      --seed 3456 --output-dir checkpoints/seed_3456            # and seeds 56802, 2025
  python train_fluency_scorer.py soup checkpoints/seed_3456 checkpoints/seed_56802 \\
      checkpoints/seed_2025 --output-dir checkpoints/normistral-11b-fluency-score
Under Slurm without torchrun, `srun python train_fluency_scorer.py train ...` works as well, given
MASTER_ADDR and MASTER_PORT in the environment.
"""

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

PROMPT = "Skriv om følgende tekst slik at den blir grammatisk korrekt:\n{source}\n\nKorreksjon:\n{target}"
REWARD_TOKEN_ID = 5  # "<reward>" in the released tokenizer, "<special_0>" in ltg/normistral-11b-warm
PAD_TOKEN = "<pad>"  # token id 3; the base tokenizer config does not declare a pad token


# ----------------------------------------------------------------------------------------------
# assemble: sentence pairs -> document pairs
# ----------------------------------------------------------------------------------------------

def assemble(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    def rand():
        return torch.rand(1).item()

    documents = []
    for cluster in args.cluster:
        sentences = []
        for file in cluster:
            for line in open(file, encoding="utf-8"):
                data = json.loads(line)
                if "good" in data:
                    sentences.append((data["good"], data["bad"]))
                else:
                    sentences.append((data["correction"], data["source"]))
        random.shuffle(sentences)

        while sentences:
            n_sentences = int(torch.empty(1).geometric_(0.3).item())
            good_document = bad_document = None
            i = 0
            while sentences:
                good, bad = sentences.pop()
                if len(good) > 256:
                    n_sentences = 1  # long sentences stay single-sentence documents
                if rand() < 0.1:
                    bad = good  # the bad document then differs in its other sentences only
                if rand() < 0.01:
                    good, bad = good.upper(), bad.upper()
                if rand() < 0.01:
                    good, bad = f"*{good}*", f"*{bad}*"
                elif rand() < 0.01:
                    good, bad = f"**{good}**", f"**{bad}**"

                if good_document is None:
                    if rand() < 0.001:
                        heading = "#" * int(torch.randint(1, 5, (1,)).item()) + " "
                        good, bad = heading + good, heading + bad
                    good_document, bad_document = good, bad
                else:
                    separator = "\n\n" if rand() < 0.2 else "\n" if rand() < 0.1 else " "
                    good_document += separator + good
                    bad_document += separator + bad

                i += 1
                if good_document == bad_document:
                    continue  # keep adding sentences until the two sides differ
                if i >= n_sentences:
                    break
            documents.append({"good": good_document, "bad": bad_document})

    random.shuffle(documents)
    with open(args.output, "w", encoding="utf-8") as f:
        for document in documents:
            f.write(json.dumps(document, ensure_ascii=False) + "\n")
    print(f"{len(documents)} document pairs written to {args.output}")


# ----------------------------------------------------------------------------------------------
# train
# ----------------------------------------------------------------------------------------------

def setup_distributed():
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
    world_size = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", 1)))
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=torch.device("cuda", local_rank))
    return rank, world_size


def load_pairs(path):
    pairs = []
    for line in open(path, encoding="utf-8"):
        data = json.loads(line)
        good, bad = (data["good"], data["bad"]) if "good" in data else (data["correction"], data["source"])
        if good.strip() and bad.strip() and good.strip() != bad.strip():
            pairs.append((good, bad))
    return pairs


def encode_pairs(pairs, tokenizer, max_length, rank, world_size, seed, original_format):
    """Tokenise this rank's share of the pairs; returns a list of (input_ids [2, L], lengths [2]).

    original_format=True reproduces the original training inputs: the prompt's source text is, at
    random, the good text, the bad text or the target itself, and the <reward> token is appended.
    original_format=False is the released inference format: source == target and no extra token.
    """
    rng = random.Random(seed)
    pairs = list(pairs)
    rng.shuffle(pairs)
    pairs = pairs[: len(pairs) - len(pairs) % world_size][rank::world_size]

    encoded = []
    for good, bad in pairs:
        if original_format:
            good_source, bad_source = rng.choice([(good, bad), (bad, good), (good, good), (bad, bad)])
        else:
            good, bad = good.strip(), bad.strip()
            good_source, bad_source = good, bad

        sequences = []
        for source, target in ((good_source, good), (bad_source, bad)):
            ids = tokenizer(PROMPT.format(source=source, target=target)).input_ids  # starts with <s>
            sequences.append(ids[: max_length - 1] + [REWARD_TOKEN_ID] if original_format else ids[:max_length])
        if sequences[0] == sequences[1]:
            continue

        input_ids = torch.full((2, max(len(s) for s in sequences)), tokenizer.pad_token_id, dtype=torch.long)
        for i, sequence in enumerate(sequences):
            input_ids[i, : len(sequence)] = torch.tensor(sequence)
        encoded.append((input_ids, torch.tensor([len(s) for s in sequences])))

    # every rank must run the same number of forward passes (FSDP collectives)
    n = torch.tensor(len(encoded), device="cuda")
    dist.all_reduce(n, op=dist.ReduceOp.MIN)
    return encoded[: int(n)]


class FluencyScorer(nn.Module):
    """One logit per sequence from a MistralForSequenceClassification run with bidirectional attention."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, lengths, original_head):
        n = input_ids.size(1)
        mask = torch.full((input_ids.size(0), 1, n, n), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device=input_ids.device)
        for i, length in enumerate(lengths.tolist()):
            mask[i, :, :length, :length] = 0.0  # every real token attends to every real token
        hidden = self.model.model(input_ids=input_ids, attention_mask=mask).last_hidden_state  # final norm applied
        hidden = hidden[torch.arange(input_ids.size(0), device=input_ids.device), lengths - 1]  # last real token
        if original_head:
            hidden = self.model.model.norm(hidden)  # the original run applied the final norm a second time
        return self.model.score(hidden).float().squeeze(-1)


@torch.no_grad()
def evaluate(scorer, pairs, log):
    scorer.eval()
    counts = torch.zeros(2, device="cuda")
    for input_ids, lengths in pairs:
        good, bad = scorer(input_ids.cuda(), lengths.cuda(), original_head=False)
        counts += torch.stack([(good > bad).float(), torch.ones((), device="cuda")])
    dist.all_reduce(counts)
    log(f"held-out pairwise accuracy {counts[0] / counts[1]:.4f} over {int(counts[1])} pairs (released inference format)")
    scorer.train()


def save_model(scorer, tokenizer, output_dir, main):
    """Gather the sharded fp32 weights, cast them to bf16 and write a standard transformers checkpoint."""
    state_dict = {}
    for name, parameter in scorer.model.named_parameters():
        full = parameter.full_tensor() if isinstance(parameter, DTensor) else parameter
        if main:
            state_dict[name] = full.detach().to(torch.bfloat16).cpu()
        del full
    if main:
        with torch.device("meta"):
            skeleton = AutoModelForSequenceClassification.from_config(scorer.model.config, torch_dtype=torch.bfloat16)
        skeleton.save_pretrained(output_dir, state_dict=state_dict, safe_serialization=True)
        tokenizer.save_pretrained(output_dir)
    dist.barrier()


def train(args):
    rank, world_size = setup_distributed()
    main = rank == 0
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.pairs_per_step % world_size:
        raise SystemExit(f"--pairs-per-step {args.pairs_per_step} must be divisible by the number of GPUs {world_size}")
    pairs_per_rank = args.pairs_per_step // world_size

    def log(message):
        if main:
            print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = PAD_TOKEN
    if REWARD_TOKEN_ID not in tokenizer.added_tokens_decoder:
        raise SystemExit(f"token id {REWARD_TOKEN_ID} is not a special token of this tokenizer")

    original_format = not args.released_format
    train_pairs = encode_pairs(load_pairs(args.train_data), tokenizer, args.max_length, rank, world_size, args.seed, original_format)
    validation_pairs = []
    if args.validation_data:
        validation_pairs = encode_pairs(load_pairs(args.validation_data), tokenizer, args.max_length, rank, world_size, 42, False)
    n_steps = len(train_pairs) // pairs_per_rank
    if args.max_steps:
        n_steps = min(n_steps, args.max_steps)
    log(f"{len(train_pairs) * world_size} training pairs -> {n_steps} steps of {args.pairs_per_step} pairs on {world_size} GPUs; "
        f"{len(validation_pairs) * world_size} validation pairs")

    config = AutoConfig.from_pretrained(args.base_model, num_labels=1, pad_token_id=tokenizer.pad_token_id, use_cache=False)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, config=config, torch_dtype=torch.bfloat16)
    model.score.weight.data.zero_()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    scorer = FluencyScorer(model)

    # FSDP2: fp32 master weights sharded over all GPUs, bf16 all-gathered weights for compute,
    # fp32 gradient reduction.  Each decoder layer is its own unit; the rest belongs to the root.
    mesh = init_device_mesh("cuda", (world_size,))
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.model.layers:
        fully_shard(layer.float(), mesh=mesh, mp_policy=policy)
    for module in (model.model.embed_tokens, model.model.norm, model.score):
        module.float()
    fully_shard(scorer, mesh=mesh, mp_policy=policy)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    log(f"model ready: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")

    smoothing = args.label_smoothing
    for step in range(n_steps):
        scorer.train()
        started = time.time()
        stats = torch.zeros(3, device="cuda")  # loss, pairwise accuracy, score margin
        for i in range(pairs_per_rank):
            input_ids, lengths = train_pairs[step * pairs_per_rank + i]
            good, bad = scorer(input_ids.cuda(non_blocking=True), lengths.cuda(non_blocking=True), original_head=original_format)
            loss = -((1 - smoothing) * F.logsigmoid(good - bad) + smoothing * F.logsigmoid(bad - good)) / pairs_per_rank
            loss.backward()  # gradients are reduced and accumulated in fp32 across all GPUs
            stats += torch.stack([loss.detach(), (good > bad).float() / pairs_per_rank, (good - bad).detach() / pairs_per_rank])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        dist.all_reduce(stats, op=dist.ReduceOp.AVG)
        log(f"step {step + 1}/{n_steps}  loss {stats[0]:.4f}  accuracy {stats[1]:.3f}  margin {stats[2]:.3f}  ({time.time() - started:.1f}s)")
        if validation_pairs and args.validate_every and (step + 1) % args.validate_every == 0 and step + 1 < n_steps:
            evaluate(scorer, validation_pairs, log)

    save_model(scorer, tokenizer, Path(args.output_dir), main)
    log(f"model saved to {args.output_dir}")
    if validation_pairs:
        evaluate(scorer, validation_pairs, log)
    dist.destroy_process_group()


# ----------------------------------------------------------------------------------------------
# soup: uniform average of checkpoints
# ----------------------------------------------------------------------------------------------

def soup(args):
    inputs = [Path(path) for path in args.inputs]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    index_name = "model.safetensors.index.json"
    if (inputs[0] / index_name).exists():
        weight_maps = [json.loads((path / index_name).read_text())["weight_map"] for path in inputs]
        if any(weight_map != weight_maps[0] for weight_map in weight_maps[1:]):
            raise SystemExit("the checkpoints are sharded differently; re-save them with the same transformers version")
        shards = sorted(set(weight_maps[0].values()))
    else:
        shards = ["model.safetensors"]

    for shard in shards:
        total, dtypes = None, None
        for path in inputs:
            tensors = load_file(path / shard)
            if total is None:
                dtypes = {name: tensor.dtype for name, tensor in tensors.items()}
                total = {name: tensor.float() for name, tensor in tensors.items()}
            else:
                for name, tensor in tensors.items():
                    total[name] += tensor.float()
        averaged = {name: (tensor / len(inputs)).to(dtypes[name]).contiguous() for name, tensor in total.items()}
        save_file(averaged, output / shard, metadata={"format": "pt"})
        print(f"averaged {shard} over {len(inputs)} checkpoints", flush=True)

    for path in inputs[0].iterdir():  # config, tokenizer and the shard index
        if path.is_file() and not path.name.endswith(".safetensors"):
            shutil.copy(path, output / path.name)
    print(f"soup written to {output}")


# ----------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("assemble", help="join sentence pairs into document pairs")
    p.add_argument("--cluster", nargs="+", action="append", required=True, metavar="FILE",
                   help="jsonl files whose sentences may share a document; repeat per cluster (Bokmaal, Nynorsk, ...)")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=assemble)

    p = commands.add_parser("train", help="fine-tune one seed of the scorer (run with torchrun or srun)")
    p.add_argument("--base-model", default="ltg/normistral-11b-warm")
    p.add_argument("--train-data", required=True, help="jsonl of (good, bad) pairs, e.g. the output of `assemble`")
    p.add_argument("--validation-data", help="jsonl of held-out pairs, evaluated in the released inference format")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=3456, help="the released model averages the seeds 3456, 56802 and 2025")
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--pairs-per-step", type=int, default=128, help="global batch size in pairs")
    p.add_argument("--max-length", type=int, default=2048, help="maximum sequence length in tokens")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--max-steps", type=int, help="stop after this many steps (default: one epoch)")
    p.add_argument("--validate-every", type=int, default=20, help="steps between held-out evaluations, 0 = only at the end")
    p.add_argument("--gradient-checkpointing", action="store_true", help="trade compute for activation memory")
    p.add_argument("--released-format", action="store_true",
                   help="train exactly as the model is used: no <reward> token, standard classification head")
    p.set_defaults(func=train)

    p = commands.add_parser("soup", help="average the weights of several checkpoints")
    p.add_argument("inputs", nargs="+", metavar="CHECKPOINT_DIR")
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=soup)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
