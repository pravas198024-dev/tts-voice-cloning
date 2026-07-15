"""Round-3 refinement with a TRUTHFUL fitness signal:

  * matched-transcript term: synthesize the reference speaker's OWN
    transcripts and compare each synthesis to the embedding of ITS OWN
    reference clip — removes the content confound entirely.
  * cleaned target for the holdout guard: clip 01 is an embedding outlier
    (leave-one-out 0.826 vs 0.91–0.95 for the rest) and is excluded from
    the mean. (It is also one of the two longest clips, dropped from the
    matched set anyway for speed.)
  * SWA: also saves the average of the top accepted tensors — often
    generalizes better than the single best.

    python refine_matched.py --reference_dir ../reference --start voice.pt \
        --n_pc 12 --seed 3 --iters 40 --out voice_m12.pt
"""
import argparse
import glob
import os

import numpy as np
import torch

import synth
import similarity as sim
from optimize_blend import HOLDOUT_SENTENCES, synth_det
from refine_voice import stock_pca

# clips 01 and 03 are the two longest (synthesis cost) and 01 is the
# embedding outlier — matched set is the other six
MATCHED_IDX = [1, 3, 4, 5, 6, 7]          # 02,04,05,06,07,08 (0-based)
OUTLIER_IDX = 0                            # 01.wav


def load_reference(reference_dir):
    wavs = sorted(glob.glob(os.path.join(reference_dir, "*.wav")))
    with open(os.path.join(reference_dir, "transcripts.txt")) as f:
        texts = [l.strip() for l in f if l.strip()]
    assert len(wavs) == len(texts), "clip/transcript count mismatch"
    embs = [sim.embed_file(w) for w in wavs]
    cleaned = np.mean([e for i, e in enumerate(embs) if i != OUTLIER_IDX],
                      axis=0)
    cleaned /= np.linalg.norm(cleaned) + 1e-9
    pairs = [(texts[i], embs[i]) for i in MATCHED_IDX]
    return pairs, cleaned


_CACHE = {}


def fitness_matched(voice, pairs, key=None):
    if key is not None and key in _CACHE:
        return _CACHE[key]
    sims = [sim.cosine(sim.embed_wav_array(synth_det(t, voice)), e)
            for t, e in pairs]
    f = float(np.mean(sims) - 0.5 * np.std(sims))
    out = (f, [round(s, 4) for s in sims])
    if key is not None:
        _CACHE[key] = out
    return out


def holdout_sim(voice, cleaned):
    sims = [sim.cosine(sim.embed_wav_array(synth_det(t, voice)), cleaned)
            for t in HOLDOUT_SENTENCES]
    return float(np.mean(sims))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--n_pc", type=int, default=12)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="voice_matched.pt")
    args = ap.parse_args()

    pairs, cleaned = load_reference(args.reference_dir)
    voices = synth.stock_voices()
    dirs, stds = stock_pca(voices, args.n_pc)
    shape = next(iter(voices.values())).shape

    best = synth.load_voice(args.start).clone()
    best_f, sims = fitness_matched(best, pairs)
    hold0 = holdout_sim(best, cleaned)
    print(f"start matched-fitness {best_f:.4f} (sims {sims}), "
          f"holdout {hold0:.4f}")

    rng = np.random.default_rng(args.seed)
    step = args.step
    accepted_tensors = [(best_f, best.clone())]
    since = 0
    for i in range(1, args.iters + 1):
        coeff = torch.tensor(rng.standard_normal(args.n_pc),
                             dtype=torch.float32) * stds * step
        cand = best + (coeff @ dirs).reshape(shape)
        f, s = fitness_matched(cand, pairs)
        if f > best_f:
            h = holdout_sim(cand, cleaned)
            if h >= hold0 - 0.015:
                best, best_f, hold0 = cand, f, max(hold0, h)
                accepted_tensors.append((f, cand.clone()))
                since = 0
                print(f"iter {i:3d} ACCEPT fit={f:.4f} holdout={h:.4f} "
                      f"sims={s}")
                continue
            print(f"iter {i:3d} fit {f:.4f} but holdout {h:.4f} too low — "
                  f"rejected")
        since += 1
        if since >= 12:
            step *= 0.6
            since = 0
            print(f"iter {i:3d} anneal step -> {step:.3f}")

    torch.save(best, args.out)
    top = sorted(accepted_tensors, key=lambda t: -t[0])[:4]
    swa = torch.stack([t for _, t in top]).mean(0)
    swa_path = args.out.replace(".pt", "_swa.pt")
    torch.save(swa, swa_path)
    sf, ss = fitness_matched(swa, pairs)
    print(f"\nbest fit {best_f:.4f} -> {args.out}")
    print(f"SWA of top {len(top)} accepts: fit {sf:.4f} -> {swa_path}")

    import soundfile as sf_
    sf_.write(args.out.replace(".pt", "_listen.wav"),
              synth_det(pairs[0][0], best), synth.SR)
    print("wrote listen wav — GO LISTEN")


if __name__ == "__main__":
    main()
