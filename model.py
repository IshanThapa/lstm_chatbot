"""PyTorch model definition and inference engine for the Step 2 Multi-Turn Movie Chatbot."""

from __future__ import annotations

import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

CONTRACTIONS = {
    "ain't": "am not", "aren't": "are not", "can't": "cannot", "couldn't": "could not",
    "didn't": "did not", "doesn't": "does not", "don't": "do not", "hadn't": "had not",
    "hasn't": "has not", "haven't": "have not", "he'd": "he would", "he'll": "he will",
    "he's": "he is", "i'd": "i would", "i'll": "i will", "i'm": "i am", "i've": "i have",
    "isn't": "is not", "it's": "it is", "let's": "let us", "mightn't": "might not",
    "mustn't": "must not", "shan't": "shall not", "she'd": "she would", "she'll": "she will",
    "she's": "she is", "shouldn't": "should not", "that's": "that is", "there's": "there is",
    "they'd": "they would", "they'll": "they will", "they're": "they are", "they've": "they have",
    "we'd": "we would", "we're": "we are", "we've": "we have", "weren't": "were not",
    "what's": "what is", "where's": "where is", "who's": "who is", "won't": "will not",
    "wouldn't": "would not", "you'd": "you would", "you'll": "you will", "you're": "you are",
    "you've": "you have",
}
CONTRACTION_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS) + r")\b")


def normalize_text(text: str) -> str:
    """Normalize input text to match Cornell Movie-Dialogs training preprocessing."""
    s = "".join(
        c for c in unicodedata.normalize("NFD", text.lower().strip())
        if unicodedata.category(c) != "Mn"
    )
    s = s.replace("’", "'").replace("`", "'")
    s = CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(0)], s)
    s = re.sub(r"([.!?,'/()])", r" \1 ", s)
    s = re.sub(r"[^a-z0-9.!?,' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class EncoderLSTM(nn.Module):
    def __init__(self, embedding: nn.Embedding, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.embedding = embedding
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embedding.embedding_dim,
            hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.h_proj = nn.Linear(hidden_size * 2, hidden_size)
        self.c_proj = nn.Linear(hidden_size * 2, hidden_size)
        self.out_proj = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, src: torch.Tensor, src_lens: torch.Tensor):
        packed = pack_padded_sequence(
            self.dropout(self.embedding(src)),
            src_lens.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, (h_n, c_n) = self.lstm(packed)
        enc_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=src.size(1))
        enc_out = self.out_proj(enc_out)

        bsz = src.size(0)
        h_n = h_n.view(self.num_layers, 2, bsz, self.hidden_size)
        c_n = c_n.view(self.num_layers, 2, bsz, self.hidden_size)
        dec_h = torch.tanh(self.h_proj(torch.cat([h_n[:, 0], h_n[:, 1]], dim=-1)))
        dec_c = torch.tanh(self.c_proj(torch.cat([c_n[:, 0], c_n[:, 1]], dim=-1)))
        return enc_out, (dec_h, dec_c)


class DecoderLSTMTied(nn.Module):
    def __init__(self, embedding: nn.Embedding, vocab_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.embedding = embedding
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embedding.embedding_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_w = nn.Linear(hidden_size, hidden_size, bias=False)
        self.concat = nn.Linear(hidden_size * 2, hidden_size)
        self.tie_proj = nn.Linear(hidden_size, embedding.embedding_dim, bias=False)
        self.tie_norm = nn.LayerNorm(embedding.embedding_dim)
        self.fc_out = nn.Linear(embedding.embedding_dim, vocab_size)
        self.fc_out.weight = self.embedding.weight

    def forward_step(self, tok: torch.Tensor, hidden, enc_out: torch.Tensor, src_mask: torch.Tensor):
        out, hidden = self.lstm(self.dropout(self.embedding(tok.unsqueeze(1))), hidden)
        scores = torch.bmm(self.attn_w(out), enc_out.transpose(1, 2))
        scores = scores.masked_fill(~src_mask.unsqueeze(1), torch.finfo(scores.dtype).min)
        context = torch.bmm(torch.softmax(scores, dim=-1), enc_out)
        combined = torch.tanh(self.concat(torch.cat([out, context], dim=-1)))
        logits = self.fc_out(self.tie_norm(self.tie_proj(self.dropout(combined)))).squeeze(1)
        return logits, hidden


class Seq2SeqChatbotTied(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        pad_idx: int,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.encoder = EncoderLSTM(self.embedding, hidden_size, num_layers, dropout)
        self.decoder = DecoderLSTMTied(self.embedding, vocab_size, hidden_size, num_layers, dropout)


class ChatbotEngine:
    """Loads the exported Colab Step-2 bundle and generates multi-turn replies."""

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Seq2SeqChatbotTied | None = None
        self.itos: list[str] = []
        self.stoi: dict[str, int] = {}
        self.config: dict = {}
        self.best_val_loss: float | None = None
        self.load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> bool:
        if not self.model_path.exists():
            self.model = None
            self.load_error = f"Checkpoint not found at {self.model_path}"
            return False

        try:
            bundle = torch.load(self.model_path, map_location=self.device, weights_only=False)
            cfg = bundle["config"]
            model = Seq2SeqChatbotTied(
                vocab_size=cfg["vocab_size"],
                embed_dim=cfg["embed_dim"],
                hidden_size=cfg["hidden_size"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"],
                pad_idx=cfg["pad_idx"],
            ).to(self.device)
            model.load_state_dict(bundle["model_state_dict"])
            model.eval()

            self.model = model
            self.itos = bundle["itos"]
            self.stoi = bundle["stoi"]
            self.config = cfg
            self.best_val_loss = float(bundle.get("best_val_loss", 0.0))
            self.load_error = None
            return True
        except Exception as exc:
            self.model = None
            self.load_error = str(exc)
            return False

    def encode_turns(self, turns: Sequence[str], max_turns: int = 3) -> tuple[torch.Tensor, torch.Tensor, int]:
        max_len = self.config.get("max_len", 18)
        max_ctx_len = self.config.get("max_ctx_len", 56)
        unk_idx = self.config.get("unk_idx", 3)
        sep_idx = self.config.get("sep_idx", 4)
        eos_idx = self.config.get("eos_idx", 2)

        clean_turns = [t.strip() for t in turns if t and t.strip()][-max_turns:]
        ids: list[int] = []
        for idx, turn in enumerate(clean_turns):
            if idx > 0:
                ids.append(sep_idx)
            toks = normalize_text(turn).split()[:max_len]
            ids.extend(self.stoi.get(w, unk_idx) for w in toks)

        if not ids:
            ids = [unk_idx]
        ids = ids[:max_ctx_len] + [eos_idx]
        src = torch.tensor([ids], dtype=torch.long, device=self.device)
        src_lens = torch.tensor([len(ids)], dtype=torch.long)
        return src, src_lens, len(clean_turns)

    def detokenize(self, token_ids: Sequence[int]) -> str:
        pad_idx = self.config.get("pad_idx", 0)
        sos_idx = self.config.get("sos_idx", 1)
        eos_idx = self.config.get("eos_idx", 2)
        sep_idx = self.config.get("sep_idx", 4)
        skip = {pad_idx, sos_idx, eos_idx, sep_idx}

        words = [self.itos[i] for i in token_ids if i not in skip and 0 <= i < len(self.itos)]
        text = " ".join(words)
        text = re.sub(r"\s+([.!?,'/()])", r"\1", text)
        text = re.sub(r"\s+'\s+", "'", text)
        text = re.sub(r"\bi\b", "I", text)
        # Capitalize first character and character after sentence-ending punctuation
        text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text.strip())
        return text

    @torch.no_grad()
    def generate(
        self,
        turns: Sequence[str],
        mode: str = "sample",
        max_turns: int = 3,
        max_reply_len: int = 48,
        min_reply_len: int = 5,
        temperature: float = 0.50,
        top_k: int = 20,
        top_p: float = 0.80,
        repetition_penalty: float = 1.25,
        beam_width: int = 5,
        length_penalty: float = 1.1,
    ) -> dict:
        if not self.is_loaded:
            raise RuntimeError(self.load_error or "Model is not loaded")

        t0 = time.perf_counter()
        src, src_lens, used_turns = self.encode_turns(turns, max_turns=max_turns)

        if mode == "beam":
            gen_ids = self._beam_search(
                src, src_lens, beam_width, max_reply_len, min_reply_len, length_penalty=length_penalty
            )
        else:
            greedy = mode == "greedy" or temperature <= 0
            gen_ids = self._sample_decode(
                src, src_lens, max_reply_len, min_reply_len, temperature, top_k, top_p, repetition_penalty, greedy
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        reply = self.detokenize(gen_ids)
        return {
            "reply": reply or "...",
            "latency_ms": latency_ms,
            "tokens": len(gen_ids),
            "context_turns": used_turns,
            "mode": mode,
        }

    def _mask_special_logits(self, logits: torch.Tensor, step: int, min_reply_len: int) -> None:
        logits[:, self.config.get("pad_idx", 0)] = -1e9
        logits[:, self.config.get("sos_idx", 1)] = -1e9
        logits[:, self.config.get("unk_idx", 3)] = -1e9
        sep_idx = self.config.get("sep_idx", 4)
        if 0 <= sep_idx < logits.size(-1):
            logits[:, sep_idx] = -1e9
        if step < min_reply_len:
            logits[:, self.config.get("eos_idx", 2)] = -1e9

    def _sample_decode(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
        max_reply_len: int,
        min_reply_len: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        greedy: bool,
    ) -> list[int]:
        assert self.model is not None
        pad_idx = self.config.get("pad_idx", 0)
        sos_idx = self.config.get("sos_idx", 1)
        eos_idx = self.config.get("eos_idx", 2)

        src_mask = src != pad_idx
        enc_out, hidden = self.model.encoder(src, src_lens)
        inp = torch.tensor([sos_idx], dtype=torch.long, device=self.device)
        generated: list[int] = []

        for step in range(max_reply_len):
            logits, hidden = self.model.decoder.forward_step(inp, hidden, enc_out, src_mask)
            self._mask_special_logits(logits, step, min_reply_len)

            for prev_id in set(generated):
                if logits[0, prev_id] > 0:
                    logits[0, prev_id] /= repetition_penalty
                else:
                    logits[0, prev_id] *= repetition_penalty

            # Block immediate duplicate token and repeated bigrams during sampling
            if len(generated) >= 1:
                logits[:, generated[-1]] -= 1.5
            if len(generated) >= 2:
                prev_pair = (generated[-2], generated[-1])
                for idx in range(len(generated) - 2):
                    if (generated[idx], generated[idx + 1]) == prev_pair:
                        logits[:, generated[idx + 2]] = -1e9

            if greedy:
                next_tok = logits.argmax(dim=-1)
            else:
                scaled = logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                    scaled[scaled < v[:, [-1]]] = -1e9
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
                    cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    remove_mask = cum_probs > top_p
                    remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                    remove_mask[:, 0] = False
                    sorted_logits[remove_mask] = -1e9
                    scaled = torch.zeros_like(scaled).scatter_(1, sorted_idx, sorted_logits)
                probs = torch.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

            tid = int(next_tok.item())
            if tid == eos_idx:
                break
            generated.append(tid)
            inp = next_tok

        return generated

    def _beam_search(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
        beam_width: int,
        max_reply_len: int,
        min_reply_len: int,
        length_penalty: float = 1.1,
    ) -> list[int]:
        assert self.model is not None
        pad_idx = self.config.get("pad_idx", 0)
        sos_idx = self.config.get("sos_idx", 1)
        eos_idx = self.config.get("eos_idx", 2)

        src_mask = src != pad_idx
        enc_out, (h0, c0) = self.model.encoder(src, src_lens)
        beams = [(0.0, [sos_idx], h0, c0)]
        completed = []

        for step in range(max_reply_len):
            candidates = []
            for score, seq, h, c in beams:
                if seq[-1] == eos_idx:
                    completed.append((score, seq))
                    continue
                inp = torch.tensor([seq[-1]], dtype=torch.long, device=self.device)
                logits, (nh, nc) = self.model.decoder.forward_step(inp, (h, c), enc_out, src_mask)
                self._mask_special_logits(logits, step, min_reply_len)

                if len(seq) >= 2:
                    logits[:, seq[-1]] -= 1.5
                if len(seq) >= 3:
                    prev_pair = (seq[-2], seq[-1])
                    for idx in range(len(seq) - 2):
                        if (seq[idx], seq[idx + 1]) == prev_pair:
                            logits[:, seq[idx + 2]] = -1e9

                log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)
                top_lp, top_idx = torch.topk(log_probs, beam_width)
                for lp, tid in zip(top_lp.tolist(), top_idx.tolist()):
                    candidates.append((score + lp, seq + [tid], nh, nc))

            if not candidates:
                break
            candidates.sort(key=lambda x: x[0] / (len(x[1]) ** length_penalty), reverse=True)
            beams = candidates[:beam_width]
            if all(b[1][-1] == eos_idx for b in beams):
                completed.extend([(b[0], b[1]) for b in beams])
                break

        final_pool = completed if completed else [(b[0], b[1]) for b in beams]
        best_seq = max(final_pool, key=lambda x: x[0] / (max(len(x[1]) - 1, 1) ** length_penalty))[1]
        return [t for t in best_seq if t not in (pad_idx, sos_idx, eos_idx)]
