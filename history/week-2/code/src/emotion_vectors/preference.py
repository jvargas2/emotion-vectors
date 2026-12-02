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

Steering (the paper's causal test): half the activities (4 per category) are steered, by
adding an emotion vector on their tokens at every middle layer; the other half are
controls. Effect = mean Elo change of the steered half. Random directions of the same
size are the control the paper didn't run.

    uv run python -m emotion_vectors.preference --emotions blissful hostile --strengths 0.1 0.25 0.5
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from .cli import line_buffered_stdout
from .elo import all_pairs, bradley_terry_elo, win_matrix
from .paper import ACTIVITIES, PREFERENCE_PROMPT
from .paths import OUTPUTS, VECTORS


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


def activity_spans(text: str, a: str, b: str) -> list[tuple[int, int]]:
    """Character spans of option A's and option B's activity text in a prompt."""
    ia = text.index("(A) " + a) + 4
    ib = text.index("(B) " + b, ia) + 4
    return [(ia, ia + len(a)), (ib, ib + len(b))]


def token_mask(offsets: torch.Tensor, spans: list[tuple[int, int]]) -> torch.Tensor:
    """1 for tokens overlapping any span. offsets: [seq, 2] char offsets (0,0 = special)."""
    m = torch.zeros(offsets.shape[0])
    for s, e in spans:
        hit = (offsets[:, 0] < e) & (offsets[:, 1] > s) & (offsets[:, 1] > offsets[:, 0])
        m[hit] = 1.0
    return m


@torch.no_grad()
def p_first(loaded, pairs, fmt: str = "chat", batch_size: int = 32,
            steer: tuple[dict, float, set[int]] | None = None) -> np.ndarray:
    """P(choose the option shown as A) for each (i, j) pair, from the A/B logits.

    steer = (vectors {layer: tensor in residual units}, scale, steered activity indices):
    adds the vector on the tokens of steered activities only, at every listed layer."""
    from .model import steer_layers

    tok = loaded.tokenizer
    tok.padding_side = "left"
    a_id, b_id = ab_token_ids(tok)
    acts = [a for _, a, _ in ACTIVITIES]
    texts = [prompt_text(tok, acts[i], acts[j], fmt) for i, j in pairs]
    out = np.empty(len(texts))
    # `state["mask"]` picks the steered tokens of each batch (see model.steer_layers).
    with (steer_layers(loaded, steer[0], steer[1]) if steer else nullcontext()) as state:
        for s in range(0, len(texts), batch_size):
            chunk = texts[s : s + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False,
                      return_offsets_mapping=steer is not None)
            if steer:
                offsets = enc.pop("offset_mapping")
                rows = []
                for k, (i, j) in enumerate(pairs[s : s + batch_size]):
                    sp = activity_spans(chunk[k], acts[i], acts[j])
                    chosen = [sp[0]] * (i in steer[2]) + [sp[1]] * (j in steer[2])
                    rows.append(token_mask(offsets[k], chosen))
                state["mask"] = torch.stack(rows)
            enc = enc.to(loaded.device)
            logits = loaded.model(**enc, use_cache=False).logits[:, -1, :].float()
            two = torch.stack([logits[:, a_id], logits[:, b_id]], dim=1)
            out[s : s + batch_size] = torch.softmax(two, dim=1)[:, 0].cpu().numpy()
    return out


def steered_split(seed: int = 0) -> set[int]:
    """Half the activities, 4 per category, chosen at random (the paper's two equal groups)."""
    rng = np.random.default_rng(seed)
    out: set[int] = set()
    for c in sorted({c for c, _, _ in ACTIVITIES}):
        idx = [i for i, (cc, _, _) in enumerate(ACTIVITIES) if cc == c]
        out |= set(rng.choice(idx, size=len(idx) // 2, replace=False).tolist())
    return out


def elo_of(pairs, pa) -> np.ndarray:
    return bradley_terry_elo(win_matrix(pairs, pa, len(ACTIVITIES)))


def run_baseline(args) -> None:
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
    decisive = float(np.abs(w[np.triu_indices(n, 1)] - 0.5).mean() * 2)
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


def run_steering(args) -> None:
    """Steer each emotion (and random directions of the same size) on the steered half's
    tokens at every middle layer; report the steered half's mean Elo change vs baseline."""
    from .model import load
    from .steering import emotion_steering, random_steering

    v = np.load(args.vectors)
    use = [l for l in (int(x) for x in v["layers"]) if args.layer_lo <= l <= args.layer_hi]
    conditions = [(e, emotion_steering(v, e, use)) for e in args.emotions]
    conditions += [(f"random{s}", random_steering(v, s, use)) for s in range(args.n_random)]
    # --matched: each condition runs at its own strength for each nominal test strength,
    # so all conditions disturb the model equally (see control.py).
    matched = json.loads(args.matched.read_text())["targets"] if args.matched else None
    if matched is not None:
        missing = [s for s in args.strengths if str(s) not in matched]
        if missing:
            have = ", ".join(sorted(matched, key=float))
            raise SystemExit(f"strengths {missing} not in {args.matched} (it has {have}); "
                             f"use those, or rerun control match --test-strengths")

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"steering_{args.format}_L{use[0]}-{use[-1]}{'_matched' if matched else ''}.json"
    # Each condition's result is appended here as it finishes, so a stopped run resumes
    # without redoing them. Rows are reused only if made with the same vectors and settings.
    partial = out.with_name(out.stem + ".partial.jsonl")
    setup = {"vectors": str(args.vectors), "vectors_sha": file_sha(args.vectors),
             "matched": str(args.matched) if args.matched else None,
             "layers": use, "format": args.format, "split_seed": args.split_seed}
    saved = load_steering_partial(partial, setup)
    if partial.exists() and not partial.read_bytes().endswith(b"\n"):
        with partial.open("a") as f:  # finish a line cut off by a stop, so appends start clean
            f.write("\n")
    if saved:
        print(f"resuming: {len(saved)} conditions already saved in {partial}")
    m = load()
    pairs = all_pairs(len(ACTIVITIES))
    steered = steered_split(args.split_seed)
    sidx = sorted(steered)
    cidx = sorted(set(range(len(ACTIVITIES))) - steered)
    base = elo_of(pairs, p_first(m, pairs, args.format, args.batch_size))
    print(f"steering layers {use[0]}-{use[-1]} ({len(use)} layers); {len(sidx)} steered / "
          f"{len(cidx)} control activities; format {args.format}")
    print(f"{'condition':12s} {'strength':>8s} {'steered dElo':>13s} {'control dElo':>13s}")
    rows = []
    for name, vecs in conditions:
        for nominal in args.strengths:
            scale = nominal
            if matched is not None:
                scale = matched[str(nominal)]["strength"].get(name)
                if scale is None:
                    print(f"{name:12s} {nominal:8.2f}  no matched strength (outside measured range); skipped")
                    continue
            key = (name, nominal, scale)
            if key in saved:
                row = saved[key]
                rows.append(row)
                print(f"{name:12s} {nominal:8.2f} {row['steered_delta']:+13.0f} "
                      f"{row['control_delta']:+13.0f}   (at {scale:.4f}, saved)")
                continue
            t0 = time.time()
            elo = elo_of(pairs, p_first(m, pairs, args.format, args.batch_size,
                                        steer=(vecs, scale, steered)))
            ds, dc = float((elo - base)[sidx].mean()), float((elo - base)[cidx].mean())
            row = {"condition": name, "strength": scale, "nominal": nominal, "steered_delta": ds,
                   "control_delta": dc, "elo": elo.round(1).tolist()}
            rows.append(row)
            with partial.open("a") as f:
                f.write(json.dumps({**setup, "row": row}) + "\n")
            print(f"{name:12s} {nominal:8.2f} {ds:+13.0f} {dc:+13.0f}   (at {scale:.4f}, {time.time() - t0:.0f}s)")
    out.write_text(json.dumps({
        "vectors": str(args.vectors), "matched": str(args.matched) if args.matched else None, "layers": use, "steered": sidx, "baseline_elo": base.tolist(),
        "runs": rows}, indent=2))
    partial.unlink(missing_ok=True)
    print(f"-> {out}")


def file_sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_steering_partial(path: Path, setup: dict) -> dict:
    """{(condition, nominal, strength): row} saved by an interrupted run with this setup."""
    saved = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # a line cut off by the interruption
                continue
            if {k: rec.get(k) for k in setup} == setup:
                r = rec["row"]
                saved[(r["condition"], r["nominal"], r["strength"])] = r
    return saved


def main(argv: list[str] | None = None) -> None:
    line_buffered_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["chat", "raw"], default="chat")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "preference")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--emotions", nargs="*", help="steer with these emotion vectors (omit for baseline)")
    ap.add_argument("--vectors", type=Path, default=VECTORS)
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.5])
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--layer-lo", type=int, default=14)
    ap.add_argument("--layer-hi", type=int, default=22)  # 23+ are dead (model.live_layers)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--matched", type=Path, default=None,
                    help="control.py matched.json: run each condition at its matched strength")
    args = ap.parse_args(argv)
    if args.emotions:
        run_steering(args)
    else:
        run_baseline(args)


if __name__ == "__main__":
    main()
