"""Benchmark suite for comparing Movie Chatbot checkpoints and BM25+LSTM strategies."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from bm25_searcher import BM25Searcher
from model import ChatbotEngine, normalize_text

LINE_ID_RE = re.compile(r"L\d+")

TEST_PROMPTS: list[list[str]] = [
    ["Hello, how are you doing today?"],
    ["I think we have a big problem."],
    ["Where are we going?"],
    ["Why did you lie to me?"],
    ["Tell me the truth."],
    ["What happened to the money we left in the car?"],
    ["Did you really think nobody would find out about this?"],
    ["I cannot stay here any longer, it is not safe."],
    ["Wait a minute, are you telling me the police were already here?"],
    ["How long have you been working for them?"],
    ["Hello, how are you doing today?", "I am fine.", "You do not sound fine to me."],
    ["We need to talk about last night.", "There is nothing to talk about.", "Yes there is, everyone saw what you did."],
    ["Where is the key?", "I gave it to Sarah.", "Sarah left town two hours ago."],
    ["Are you coming with us?", "I have to finish this job first.", "If you stay behind, you will never make it out."],
    ["Do you trust him?", "I have known him for ten years.", "Ten years does not mean he would not betray you."],
    ["What are you doing up so late?"],
    ["I thought you promised never to come back here."],
    ["Can you explain why my name is on this report?"],
    ["Let us just get out of here before anyone sees us."],
    ["Is there any chance we can fix this before tomorrow morning?"],
]


def distinct_n(replies: list[str], n: int) -> float:
    ngrams: list[tuple[str, ...]] = []
    for r in replies:
        toks = normalize_text(r).split()
        if len(toks) >= n:
            ngrams.extend(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
    if not ngrams:
        return 0.0
    return round(len(set(ngrams)) / len(ngrams), 4)


def _parse_tsv_line(raw: str) -> list[str]:
    line = raw.rstrip("\r\n")
    if line.startswith('"') and line.endswith('"') and "\t" in line:
        line = line[1:-1].replace('""', '"')
    return line.split("\t", maxsplit=4)


def eval_corpus_sample(
    engine: ChatbotEngine,
    lines_path: Path,
    convs_path: Path,
    max_pairs: int = 500,
) -> dict | None:
    if not engine.is_loaded or not lines_path.exists() or not convs_path.exists():
        return None

    id2toks: dict[str, list[str]] = {}
    with lines_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            parts = _parse_tsv_line(raw)
            if len(parts) >= 5 and parts[4].strip():
                toks = normalize_text(parts[4]).split()
                if toks:
                    id2toks[parts[0].strip()] = toks

    max_len = int(engine.config.get("max_len", 18))
    max_ctx_len = int(engine.config.get("max_ctx_len", 56))
    pad_idx = int(engine.config.get("pad_idx", 0))
    sos_idx = int(engine.config.get("sos_idx", 1))
    eos_idx = int(engine.config.get("eos_idx", 2))
    unk_idx = int(engine.config.get("unk_idx", 3))
    sep_idx = int(engine.config.get("sep_idx", 4))

    pairs: list[tuple[list[int], list[int]]] = []
    tgt_lengths: list[int] = []
    with convs_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            parts = _parse_tsv_line(raw)
            if len(parts) < 4:
                continue
            lids = [lid for lid in LINE_ID_RE.findall(parts[3]) if lid in id2toks]
            turns = [id2toks[lid] for lid in lids]
            for i in range(1, len(turns)):
                a_toks = turns[i]
                tgt_lengths.append(len(a_toks))
                if not (1 <= len(a_toks) <= max_len) or not all(w in engine.stoi for w in a_toks):
                    continue
                hist = turns[max(0, i - 3) : i]
                ctx: list[int] = []
                for idx, t in enumerate(hist):
                    if idx > 0:
                        ctx.append(sep_idx)
                    ctx.extend(engine.stoi.get(w, unk_idx) for w in t[:max_len])
                if 1 <= len(ctx) <= max_ctx_len:
                    pairs.append((ctx + [eos_idx], [sos_idx] + [engine.stoi[w] for w in a_toks] + [eos_idx]))
            if len(pairs) >= max_pairs * 4:
                break

    if not pairs:
        return None
    rng = np.random.default_rng(42)
    chosen = rng.choice(len(pairs), size=min(max_pairs, len(pairs)), replace=False)
    sample_pairs = [pairs[int(i)] for i in chosen]

    crit = nn.CrossEntropyLoss(ignore_index=pad_idx, reduction="sum")
    assert engine.model is not None
    engine.model.eval()
    total_loss, total_toks = 0.0, 0
    with torch.no_grad():
        for src_ids, tgt_ids in sample_pairs:
            src = torch.tensor([src_ids], dtype=torch.long, device=engine.device)
            src_lens = torch.tensor([len(src_ids)], dtype=torch.long)
            tgt = torch.tensor([tgt_ids], dtype=torch.long, device=engine.device)
            src_mask = src != pad_idx
            enc_out, hidden = engine.model.encoder(src, src_lens)
            inp = tgt[:, 0]
            logits_list = []
            for t in range(1, tgt.shape[1]):
                logits, hidden = engine.model.decoder.forward_step(inp, hidden, enc_out, src_mask)
                logits_list.append(logits)
                inp = tgt[:, t]
            logits_seq = torch.stack(logits_list, dim=1)
            loss = crit(logits_seq.reshape(-1, logits_seq.size(-1)), tgt[:, 1:].reshape(-1))
            total_loss += float(loss.item())
            total_toks += int((tgt[:, 1:] != pad_idx).sum().item())

    avg_loss = total_loss / max(total_toks, 1)
    return {
        "evaluated_pairs": len(sample_pairs),
        "corpus_sample_loss": round(avg_loss, 4),
        "corpus_sample_ppl": round(float(np.exp(avg_loss)), 2),
        "corpus_turns_gt_max_len_pct": round(100.0 * sum(1 for l in tgt_lengths if l > max_len) / max(len(tgt_lengths), 1), 1),
        "corpus_turns_le_3_tok_pct": round(100.0 * sum(1 for l in tgt_lengths if l <= 3) / max(len(tgt_lengths), 1), 1),
    }


def run_benchmark(
    model_path: Path,
    bm25_paths: list[Path],
    lines_path: Path,
    convs_path: Path,
    out_path: Path | None,
) -> dict:
    engine = ChatbotEngine(model_path)
    if not engine.load():
        raise RuntimeError(f"Failed to load checkpoint: {engine.load_error}")

    assert engine.model is not None
    param_count = sum(p.numel() for p in engine.model.parameters())

    configs = [
        {"name": "legacy_sample", "mode": "sample", "min_reply_len": 1, "max_reply_len": 24, "length_penalty": 0.75},
        {"name": "legacy_beam", "mode": "beam", "min_reply_len": 1, "max_reply_len": 24, "length_penalty": 0.75},
        {"name": "tuned_sample", "mode": "sample", "min_reply_len": 5, "max_reply_len": 48, "length_penalty": 1.1},
        {"name": "tuned_beam", "mode": "beam", "min_reply_len": 5, "max_reply_len": 48, "length_penalty": 1.1},
    ]

    torch.manual_seed(42)
    results_by_cfg: dict[str, dict] = {}
    for cfg in configs:
        replies: list[str] = []
        tok_lens: list[int] = []
        latencies: list[float] = []
        samples: list[dict] = []

        for idx, turns in enumerate(TEST_PROMPTS):
            res = engine.generate(
                turns=turns,
                mode=cfg["mode"],
                max_turns=3,
                min_reply_len=cfg["min_reply_len"],
                max_reply_len=cfg["max_reply_len"],
                length_penalty=cfg["length_penalty"],
            )
            replies.append(res["reply"])
            tok_lens.append(int(res["tokens"]))
            latencies.append(float(res["latency_ms"]))
            if idx < 6:
                samples.append({"prompt": turns[-1], "reply": res["reply"], "tokens": res["tokens"]})

        arr_len = np.array(tok_lens)
        arr_lat = np.array(latencies)
        top_repeats = Counter(replies).most_common(3)
        results_by_cfg[cfg["name"]] = {
            "settings": cfg,
            "avg_tokens": round(float(arr_len.mean()), 2),
            "median_tokens": float(np.median(arr_len)),
            "min_tokens": int(arr_len.min()),
            "max_tokens": int(arr_len.max()),
            "short_reply_le_3_pct": round(100.0 * float((arr_len <= 3).mean()), 1),
            "distinct_1": distinct_n(replies, 1),
            "distinct_2": distinct_n(replies, 2),
            "avg_latency_ms": round(float(arr_lat.mean()), 1),
            "p95_latency_ms": round(float(np.percentile(arr_lat, 95)), 1),
            "top_repeated_replies": top_repeats,
            "sample_outputs": samples,
        }

    searcher = BM25Searcher(bm25_paths)
    bm25_stats = None
    if searcher.load_cache():
        bm25_replies, bm25_lats, bm25_scores = [], [], []
        for turns in TEST_PROMPTS:
            t0 = time.perf_counter()
            hits = searcher.search(turns[-1], history=turns[:-1], top_k=5, min_reply_tokens=5)
            bm25_lats.append((time.perf_counter() - t0) * 1000.0)
            if hits:
                bm25_replies.append(hits[0].candidate_reply)
                bm25_scores.append(hits[0].bm25_score)
        bm25_tok_lens = [len(normalize_text(r).split()) for r in bm25_replies]
        bm25_stats = {
            "num_chunks": len(searcher.chunks),
            "avg_chunk_tokens": round(searcher.avg_chunk_tokens, 1),
            "embed_backend": searcher.embed_backend,
            "hit_rate_pct": round(100.0 * len(bm25_replies) / len(TEST_PROMPTS), 1),
            "avg_reply_tokens": round(float(np.mean(bm25_tok_lens)), 2) if bm25_tok_lens else 0.0,
            "avg_bm25_score": round(float(np.mean(bm25_scores)), 2) if bm25_scores else 0.0,
            "avg_latency_ms": round(float(np.mean(bm25_lats)), 1),
        }

    corpus_eval = eval_corpus_sample(engine, lines_path, convs_path, max_pairs=400)

    report = {
        "model_path": str(model_path),
        "device": str(engine.device),
        "parameters": param_count,
        "checkpoint_config": engine.config,
        "checkpoint_best_val_loss": round(float(engine.best_val_loss or 0.0), 4),
        "checkpoint_best_val_ppl": round(float(np.exp(engine.best_val_loss or 0.0)), 2),
        "corpus_eval": corpus_eval,
        "decoding_benchmarks": results_by_cfg,
        "bm25_benchmark": bm25_stats,
    }

    if out_path:
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Benchmark Movie Chatbot checkpoint & BM25 index.")
    parser.add_argument("--model", type=Path, default=base / "movie_chatbot_step2.pt")
    parser.add_argument("--out", type=Path, default=base / "benchmark_baseline.json")
    args = parser.parse_args()

    report = run_benchmark(
        model_path=args.model,
        bm25_paths=[base / "bm25_index.pkl", base / "data_cache" / "bm25_index.pkl"],
        lines_path=base / "movie_lines.tsv",
        convs_path=base / "movie_conversations.tsv",
        out_path=args.out,
    )
    print(f"Checkpoint: {report['model_path']} | Params: {report['parameters']:,} | Val Loss: {report['checkpoint_best_val_loss']} (PPL {report['checkpoint_best_val_ppl']})")
    print(f"Config limits: max_len={report['checkpoint_config'].get('max_len')}, max_ctx_len={report['checkpoint_config'].get('max_ctx_len')}")
    if report["corpus_eval"]:
        print("Corpus sample eval:", report["corpus_eval"])
    print("\nDecoding comparison across 20 prompts:")
    for name, stats in report["decoding_benchmarks"].items():
        print(
            f"  {name:14s} | avg_tok={stats['avg_tokens']:5.2f} (min={stats['min_tokens']}, max={stats['max_tokens']}) "
            f"| <=3tok={stats['short_reply_le_3_pct']:5.1f}% | distinct-1/2={stats['distinct_1']}/{stats['distinct_2']} "
            f"| lat={stats['avg_latency_ms']}ms"
        )
    print("\nSample replies (legacy_beam vs tuned_sample):")
    for leg, tun in zip(
        report["decoding_benchmarks"]["legacy_beam"]["sample_outputs"],
        report["decoding_benchmarks"]["tuned_sample"]["sample_outputs"],
    ):
        print(f"  Prompt: {leg['prompt']}")
        print(f"    legacy_beam  ({leg['tokens']} tok): {leg['reply']}")
        print(f"    tuned_sample ({tun['tokens']} tok): {tun['reply']}")


if __name__ == "__main__":
    main()
