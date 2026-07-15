"""Stage 2 of the ladder: search convex-blend WEIGHTS over the top-K stock
voices (instead of naive 50/50), with a multi-sentence fitness.

Why blend space instead of raw randn perturbation:
  * each synthesis uses ONE of the 510 rows (picked by phoneme count);
    randn_like perturbs the other 509 blindly and gains evaporate on
    unseen sentences. A convex blend of real voices moves ALL rows
    coherently and stays on the "natural voice" manifold, so it cannot
    drift into raspy metric-gamed audio.
  * fitness = mean similarity over 3 varied-length sentences minus a
    consistency penalty (std), so one lucky sentence can't dominate.

    python optimize_blend.py --reference_dir ../reference --out voice_blend.pt
"""
import argparse
import json

import numpy as np
import torch

import synth
import similarity as sim

# varied lengths -> hit different rows of the 510-row style tensor;
# styled like the reference transcripts (conversational / support calls)
FIT_SENTENCES = [
    "Thanks for calling, how can I help you today?",
    "Your appointment has been moved to Thursday afternoon at four fifteen.",
    "I checked with the delivery team, and your package should arrive before noon tomorrow.",
    # widened after round 1: 3 sentences was too small a sample — the
    # greedy search rejected zm_yunxia, yet blends containing it won on
    # fresh sentences. More sentences = less selection bias.
    "Sorry about the mix up, we will send a replacement first thing Monday.",
    "My favourite season is winter, mostly because of the food and festivals.",
    "You should receive a confirmation message within the next ten minutes.",
]
HOLDOUT_SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Please confirm the last four digits of your account number.",
]

_CACHE = {}


def synth_det(text, voice):
    """Kokoro synthesis is nondeterministic (~±0.005 similarity jitter,
    measured) — seed torch so every eval of the same candidate is
    identical and comparisons are fair."""
    torch.manual_seed(0)
    return synth.synthesize(text, voice)


def fitness(voice, target, texts, lam=0.5, key=None):
    if key is not None and key in _CACHE:
        return _CACHE[key]
    sims = [sim.similarity_to_target(synth_det(t, voice), target)
            for t in texts]
    f = float(np.mean(sims) - lam * np.std(sims))
    out = (f, [round(s, 4) for s in sims])
    if key is not None:
        _CACHE[key] = out
    return out


def blend(voices, names, w):
    w = np.asarray(w, dtype=np.float64)
    w = np.clip(w, 0, None)
    w = w / w.sum()
    out = sum(float(wi) * voices[n] for wi, n in zip(w, names) if wi > 1e-6)
    return out, w


def wkey(names, w):
    return tuple((n, round(float(x), 3)) for n, x in zip(names, w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default="voice_blend.pt")
    args = ap.parse_args()

    target = sim.target_embedding(args.reference_dir)
    voices = synth.stock_voices()

    # rank all stock voices with the SAME multi-sentence fitness (not the
    # single-sentence ranking blend.py used) — but that is 54*3 syntheses;
    # instead reuse blend.py's 1-sentence ranking to shortlist, then
    # re-rank the shortlist properly.
    print("shortlisting with 1-sentence similarity ...")
    quick = []
    for name, v in voices.items():
        s = sim.similarity_to_target(
            synth_det(FIT_SENTENCES[0], v), target)
        quick.append((s, name))
        print(f"  {name:20s} {s:.4f}")
    quick.sort(reverse=True)
    names = [n for _, n in quick[:args.topk]]
    print(f"\ntop-{args.topk} shortlist: {names}")

    print("\nre-ranking shortlist with 3-sentence fitness ...")
    ranked = []
    for n in names:
        f, sims = fitness(voices[n], target, FIT_SENTENCES,
                          key=wkey([n], [1.0]))
        ranked.append((f, n))
        print(f"  {n:20s} fit={f:.4f}  sims={sims}")
    ranked.sort(reverse=True)
    names = [n for _, n in ranked]

    # greedy forward blending: start from the best voice, repeatedly try
    # mixing in each other voice at a few alphas, keep the best improvement
    w = np.zeros(len(names))
    w[0] = 1.0
    best_f, _ = fitness(blend(voices, names, w)[0], target, FIT_SENTENCES,
                        key=wkey(names, w))
    print(f"\nstart: 100% {names[0]}  fitness={best_f:.4f}")

    history = [(best_f, w.copy())]
    for r in range(1, args.rounds + 1):
        improved = False
        for j in range(len(names)):
            for alpha in (0.25, 0.5):
                e = np.zeros_like(w); e[j] = 1.0
                cand_w = (1 - alpha) * w + alpha * e
                v, cw = blend(voices, names, cand_w)
                f, sims = fitness(v, target, FIT_SENTENCES,
                                  key=wkey(names, cw))
                tag = " *" if f > best_f else ""
                print(f"  r{r} +{alpha:.2f}*{names[j]:16s} f={f:.4f}{tag}")
                if f > best_f:
                    best_f, w, improved = f, cand_w, True
        history.append((best_f, w.copy()))
        print(f"round {r}: best fitness {best_f:.4f}  weights="
              f"{ {n: round(float(x),3) for n,x in zip(names,w) if x>0.01} }")
        if not improved:
            print("no improvement this round — stopping early")
            break

    v, w = blend(voices, names, w)
    torch.save(v, args.out)
    print(f"\nsaved {args.out}")
    print("final weights:",
          {n: round(float(x), 3) for n, x in zip(names, w) if x > 0.01})

    # holdout validation + listening checkpoints
    hf, hsims = fitness(v, target, HOLDOUT_SENTENCES)
    print(f"HOLDOUT fitness {hf:.4f}  sims={hsims}")
    import soundfile as sf
    for i, t in enumerate(FIT_SENTENCES[:1] + HOLDOUT_SENTENCES[:1]):
        sf.write(f"listen_blend_{i}.wav", synth.synthesize(t, v), synth.SR)
    print("wrote listen_blend_0.wav / listen_blend_1.wav — GO LISTEN")

    with open("blend_search_log.json", "w") as fjson:
        json.dump({"names": names,
                   "weights": [float(x) for x in w],
                   "fit": best_f, "holdout": hf}, fjson, indent=2)


if __name__ == "__main__":
    main()
