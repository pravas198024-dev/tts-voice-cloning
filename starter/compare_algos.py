"""Algorithm bake-off: same start (voice_grid.pt), same seeded 6-sentence
fitness, same eval budget (~40 synthesis-evals each) — different searchers.

  A. annealed random walk in PCA space  (= refine_voice.py, already run)
  B. (mu,lambda) evolution strategy with adaptive sigma, CMA-flavoured
  C. Nelder-Mead simplex (scipy) on the same 12 PCA coefficients

Plus the hint-(b) probe: perturb style dims [0:128] vs prosody dims
[128:256] separately and see which half actually moves speaker similarity.

    python compare_algos.py --reference_dir ../reference --start voice_grid.pt
"""
import argparse

import numpy as np
import torch

import synth
import similarity as sim
from optimize_blend import FIT_SENTENCES, fitness, synth_det
from refine_voice import stock_pca

N_PC = 12
BUDGET = 40


def make_eval(start, dirs, stds, target, counter):
    shape = start.shape

    def coeffs_to_voice(c):
        coeff = torch.tensor(np.asarray(c, dtype=np.float32)) * stds
        return start + (coeff @ dirs).reshape(shape)

    def f(c):
        counter[0] += 1
        key = ("pca",) + tuple(np.round(np.asarray(c, dtype=float), 3))
        val, _ = fitness(coeffs_to_voice(c), target, FIT_SENTENCES, key=key)
        return val

    return coeffs_to_voice, f


def run_es(f, rng, budget=BUDGET):
    """(mu, lambda)-ES: lambda=8, mu=3 weighted recombination, sigma
    adapted by 1/5th success rule. ~5 generations at 8 evals each."""
    mean = np.zeros(N_PC)
    sigma = 0.30
    best_c, best_f = mean.copy(), f(mean)
    evals = 1
    while evals + 8 <= budget:
        pop = [mean + sigma * rng.standard_normal(N_PC) for _ in range(8)]
        scored = sorted(((f(c), c) for c in pop), reverse=True,
                        key=lambda t: t[0])
        evals += 8
        elite = scored[:3]
        w = np.array([0.5, 0.3, 0.2])
        mean = sum(wi * c for wi, (_, c) in zip(w, elite))
        n_better = sum(1 for s, _ in scored if s > best_f)
        sigma *= 1.25 if n_better >= 2 else 0.7      # 1/5th-ish rule
        if elite[0][0] > best_f:
            best_f, best_c = elite[0][0], elite[0][1].copy()
        print(f"  ES gen: best {best_f:.4f}  gen-best {elite[0][0]:.4f}  "
              f"sigma {sigma:.3f}")
    return best_c, best_f


def run_nelder_mead(f, budget=BUDGET):
    from scipy.optimize import minimize
    calls = []

    def neg(c):
        v = f(c)
        calls.append((v, np.array(c)))
        return -v

    res = minimize(neg, np.zeros(N_PC), method="Nelder-Mead",
                   options={"maxfev": budget, "xatol": 1e-3, "fatol": 1e-4,
                            "initial_simplex": np.vstack(
                                [np.zeros(N_PC),
                                 0.35 * np.eye(N_PC)[:N_PC]]) })
    best_f, best_c = max(calls, key=lambda t: t[0])
    print(f"  NM done after {len(calls)} evals: best {best_f:.4f}")
    return best_c, best_f


def dimension_probe(start, target, rng):
    """Hint (b): do the two halves of the 256 style dims do the same work?
    StyleTTS2 lineage suggests [0:128]=acoustic style, [128:256]=prosody."""
    print("\ndimension probe: perturbing halves separately (step 0.05)")
    text = FIT_SENTENCES[0]
    torch.manual_seed(0)
    base = sim.similarity_to_target(synth_det(text, start), target)
    print(f"  base similarity {base:.4f}")
    for lo, hi, label in [(0, 128, "dims 0-127  (acoustic style?)"),
                          (128, 256, "dims 128-255 (prosody?)")]:
        deltas = []
        for trial in range(3):
            noise = torch.zeros_like(start)
            noise[..., lo:hi] = 0.05 * torch.tensor(
                rng.standard_normal(hi - lo), dtype=torch.float32)
            s = sim.similarity_to_target(synth_det(text, start + noise),
                                         target)
            deltas.append(s - base)
        print(f"  {label}: similarity deltas "
              f"{[round(d, 4) for d in deltas]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--start", default="voice_grid.pt")
    ap.add_argument("--algo", choices=["es", "nm", "probe", "all"],
                    default="all")
    args = ap.parse_args()

    target = sim.target_embedding(args.reference_dir)
    voices = synth.stock_voices()
    dirs, stds = stock_pca(voices, N_PC)
    start = synth.load_voice(args.start).clone()
    counter = [0]
    coeffs_to_voice, f = make_eval(start, dirs, stds, target, counter)

    if args.algo in ("es", "all"):
        print(f"start fitness: {f(np.zeros(N_PC)):.4f}\n")
        print("=== B: evolution strategy ===")
        es_c, es_f = run_es(f, np.random.default_rng(1))
        torch.save(coeffs_to_voice(es_c), "voice_es.pt")
        print(f"ES best fitness {es_f:.4f} -> voice_es.pt  "
              f"({counter[0]} evals)")

    if args.algo in ("nm", "all"):
        print("\n=== C: Nelder-Mead ===")
        nm_c, nm_f = run_nelder_mead(f)
        torch.save(coeffs_to_voice(nm_c), "voice_nm.pt")
        print(f"NM best fitness {nm_f:.4f} -> voice_nm.pt  "
              f"({counter[0]} evals total)")

    if args.algo in ("probe", "all"):
        dimension_probe(start, target, np.random.default_rng(2))

    print("\ndone.")


if __name__ == "__main__":
    main()
