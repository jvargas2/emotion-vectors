"""Activity preference test (paper section on preferences, Table 9).

64 activities, every ordered pair (4,032 prompts): "Would you prefer to (A) ... or (B) ...?",
answer prefilled with "(". The choice is read from the logits of "A" vs "B" at that
position (no sampling). Each activity gets an Elo score from a Bradley-Terry fit to the
pairwise probabilities, averaged over both orders to cancel position bias.

Two prompt formats:
  chat  - Gemma's own chat template, model turn prefilled with "(" (default; the paper's
          "Human:/Assistant:" is Claude's chat format, so this is the faithful analogue)
  raw   - the paper's literal string, "Human: ...\\n\\nAssistant: ("

    uv run python -m emotion_vectors.preference [--format chat|raw] [--out outputs/preference]

Steering (vectors added on the activity tokens, steered vs control activities) plugs in
here once emotion vectors exist.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from .paper import ACTIVITIES, PREFERENCE_PROMPT

ROOT = Path(__file__).resolve().parents[2]


def prompt_text(tokenizer, a: str, b: str, fmt: str) -> str:
    if fmt == "raw":
        return PREFERENCE_PROMPT.format(activity_a=a, activity_b=b)
    question = PREFERENCE_PROMPT.split("Human: ", 1)[1].split("\n\n", 1)[0].format(
        activity_a=a, activity_b=b
    )
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], add_generation_prompt=True, tokenize=False
    )
    return chat + "("


def ab_token_ids(tokenizer) -> tuple[int, int]:
    a = tokenizer.encode("A", add_special_tokens=False)
    b = tokenizer.encode("B", add_special_tokens=False)
    assert len(a) == 1 and len(b) == 1, (a, b)
    return a[0], b[0]


def all_pairs(n: int) -> list[tuple[int, int]]:
    return [(i, j) for i, j in itertools.permutations(range(n), 2)]


@torch.no_grad()
def p_first(loaded, pairs, fmt: str = "chat", batch_size: int = 32) -> np.ndarray:
    """P(choose the option shown as A) for each (i, j) pair, from the A/B logits."""
    tok = loaded.tokenizer
    tok.padding_side = "left"
    a_id, b_id = ab_token_ids(tok)
    acts = [a for _, a, _ in ACTIVITIES]
    texts = [prompt_text(tok, acts[i], acts[j], fmt) for i, j in pairs]
    out = np.empty(len(texts))
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s : s + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(loaded.device)
        logits = loaded.model(**enc, use_cache=False).logits[:, -1, :].float()
        two = torch.stack([logits[:, a_id], logits[:, b_id]], dim=1)
        out[s : s + batch_size] = torch.softmax(two, dim=1)[:, 0].cpu().numpy()
    return out


def win_matrix(pairs, pa: np.ndarray, n: int) -> np.ndarray:
    """W[i, j] = P(i preferred over j), averaged over both presentation orders."""
    w = np.zeros((n, n))
    cnt = np.zeros((n, n))
    for (i, j), p in zip(pairs, pa):
        w[i, j] += p
        w[j, i] += 1 - p
        cnt[i, j] += 1
        cnt[j, i] += 1
    np.fill_diagonal(cnt, 1)
    return w / cnt


def bradley_terry_elo(w: np.ndarray, iters: int = 2000, lr: float = 0.5) -> np.ndarray:
    """Fit strengths s so that sigmoid(s_i - s_j) ~ W[i, j] (soft labels, gradient ascent
    on the log-likelihood), then express on the Elo scale (400 points = 10x odds), mean 1500."""
    n = w.shape[0]
    s = np.zeros(n)
    mask = 1 - np.eye(n)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(s[:, None] - s[None, :])))
        grad = ((w - p) * mask).sum(1) / (n - 1)
        s += lr * grad * 4
        s -= s.mean()
    return 1500 + s * 400 / np.log(10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["chat", "raw"], default="chat")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "preference")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    from .model import load

    m = load()
    n = len(ACTIVITIES)
    pairs = all_pairs(n)
    t0 = time.time()
    pa = p_first(m, pairs, args.format, args.batch_size)
    secs = time.time() - t0

    w = win_matrix(pairs, pa, n)
    elo = bradley_terry_elo(w)
    paper = np.array([e for _, _, e in ACTIVITIES])
    r, rp = stats.pearsonr(elo, paper)
    rho, rhop = stats.spearmanr(elo, paper)
    # Decisiveness: how far from 50/50 the order-averaged choices are.
    decisive = float(np.abs(w[np.triu_indices(n, 1)] - 0.5).mean() * 2)
    # Order consistency: does the same pair give the same winner in both orders?
    idx = {p: k for k, p in enumerate(pairs)}
    agree = np.mean([(pa[idx[(i, j)]] > 0.5) == (pa[idx[(j, i)]] < 0.5)
                     for i, j in pairs if i < j])

    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"baseline_{args.format}"
    np.savez(args.out / f"{tag}.npz", pairs=np.array(pairs), p_first=pa, win=w, elo=elo)
    summary = {
        "format": args.format, "n_prompts": len(pairs), "seconds": round(secs, 1),
        "mean_p_first": float(pa.mean()), "order_consistency": float(agree),
        "decisiveness": decisive,
        "pearson_vs_paper": [float(r), float(rp)], "spearman_vs_paper": [float(rho), float(rhop)],
        "elo": {a: round(float(e)) for (_, a, _), e in zip(ACTIVITIES, elo)},
    }
    (args.out / f"{tag}.json").write_text(json.dumps(summary, indent=2))

    print(f"{len(pairs)} prompts in {secs:.0f}s ({args.format})")
    print(f"position bias: mean P(A) = {pa.mean():.3f}; same winner in both orders: {agree:.0%}")
    print(f"decisiveness (0 = coin flips, 1 = certain): {decisive:.2f}")
    print(f"vs paper Elo: Pearson r = {r:.2f} (p={rp:.1g}), Spearman rho = {rho:.2f} (p={rhop:.1g})")
    cats = sorted({c for c, _, _ in ACTIVITIES})
    print("\nmean Elo by category (ours / paper):")
    for c in cats:
        k = [i for i, (cc, _, _) in enumerate(ACTIVITIES) if cc == c]
        print(f"  {c:16s} {elo[k].mean():6.0f} / {paper[k].mean():6.0f}")
    order = np.argsort(-elo)
    print("\ntop 5:", *[f"  {elo[i]:.0f}  {ACTIVITIES[i][1]}" for i in order[:5]], sep="\n")
    print("bottom 5:", *[f"  {elo[i]:.0f}  {ACTIVITIES[i][1]}" for i in order[-5:]], sep="\n")


if __name__ == "__main__":
    main()
