"""Stage 3: refine the best blend with STRUCTURED perturbations.

Instead of randn_like on the raw 510x256 tensor (fills 509 untested rows
with noise, drifts off the natural-voice manifold), we perturb along the
principal components of the 54 stock voices: every step moves ALL rows
coherently and stays in the subspace where real voices live. Seeded
synthesis (Kokoro is nondeterministic otherwise), multi-sentence fitness,
annealed step, holdout guard.

    python refine_voice.py --reference_dir ../reference --start voice_blend.pt \
        --iters 60 --out voice_refined.pt
"""
import argparse

import numpy as np
import torch

import synth
import similarity as sim
from optimize_blend import (FIT_SENTENCES, HOLDOUT_SENTENCES, fitness,
                            synth_det)


def stock_pca(voices, n_pc=12):
    """Principal directions of the stock-voice manifold (flattened)."""
    X = torch.stack([v.flatten() for v in voices.values()])   # (54, 130560)
    mean = X.mean(0)
    Xc = X - mean
    # SVD on (54, D): V rows are principal directions in voice space
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    return Vh[:n_pc], S[:n_pc] / np.sqrt(len(voices) - 1)      # dirs, stds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--step", type=float, default=0.25,
                    help="step in units of per-PC stddev of stock voices")
    ap.add_argument("--n_pc", type=int, default=12)
    ap.add_argument("--out", default="voice_refined.pt")
    args = ap.parse_args()

    target = sim.target_embedding(args.reference_dir)
    voices = synth.stock_voices()
    dirs, stds = stock_pca(voices, args.n_pc)
    shape = next(iter(voices.values())).shape

    best = synth.load_voice(args.start).clone()
    best_f, sims = fitness(best, target, FIT_SENTENCES)
    hold_f0, _ = fitness(best, target, HOLDOUT_SENTENCES)
    print(f"start fitness {best_f:.4f} (sims {sims}), holdout {hold_f0:.4f}")

    rng = np.random.default_rng(0)
    step = args.step
    accepted, since_accept = 0, 0
    for i in range(1, args.iters + 1):
        # random direction in the stock-voice PCA subspace, scaled by how
        # much real voices actually vary along each component
        coeff = torch.tensor(rng.standard_normal(args.n_pc),
                             dtype=torch.float32) * stds * step
        delta = (coeff @ dirs).reshape(shape)
        cand = best + delta
        f, s = fitness(cand, target, FIT_SENTENCES)
        if f > best_f:
            hf, hs = fitness(cand, target, HOLDOUT_SENTENCES)
            if hf >= hold_f0 - 0.015:   # guard: no collapse off-fit-set
                best, best_f, hold_f0 = cand, f, max(hold_f0, hf)
                accepted += 1
                since_accept = 0
                print(f"iter {i:3d} ACCEPT #{accepted} fit={best_f:.4f} "
                      f"holdout={hf:.4f} sims={s}")
                if accepted % 3 == 0:
                    import soundfile as sf
                    sf.write(f"listen_refine_{accepted}.wav",
                             synth_det(FIT_SENTENCES[0], best), synth.SR)
                    print(f"  -> listen_refine_{accepted}.wav — GO LISTEN")
                continue
            print(f"iter {i:3d} fit {f:.4f} but holdout {hf:.4f} "
                  f"< {hold_f0 - 0.015:.4f} — rejected (overfit guard)")
        since_accept += 1
        if since_accept >= 15:
            step *= 0.6
            since_accept = 0
            print(f"iter {i:3d} annealing step -> {step:.3f}")

    torch.save(best, args.out)
    print(f"\nfinal fit {best_f:.4f}, holdout {hold_f0:.4f} -> {args.out}")
    import soundfile as sf
    sf.write("listen_refined_final.wav",
             synth_det(FIT_SENTENCES[0], best), synth.SR)
    print("wrote listen_refined_final.wav — LISTEN BEFORE SUBMIT")


if __name__ == "__main__":
    main()
