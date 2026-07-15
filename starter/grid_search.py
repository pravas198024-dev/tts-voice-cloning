"""Round-2 blend search: small grid on the af_nova / zm_yunxia / bf_lily
simplex with the WIDENED 6-sentence fitness. Motivated by the round-1
head-to-head: the naive 50/50 af_nova+zm_yunxia generalized better than
anything our 3-sentence fitness picked — the fit set was too small and
zm_yunxia was wrongly rejected.

    python grid_search.py --reference_dir ../reference --out voice_grid.pt
"""
import argparse

import torch

import synth
import similarity as sim
from optimize_blend import FIT_SENTENCES, HOLDOUT_SENTENCES, fitness


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--out", default="voice_grid.pt")
    args = ap.parse_args()

    target = sim.target_embedding(args.reference_dir)
    voices = synth.stock_voices()
    A, Z, L = voices["af_nova"], voices["zm_yunxia"], voices["bf_lily"]

    grid = []
    for z in (0.0, 0.25, 0.4, 0.5, 0.6):
        for l in (0.0, 0.1, 0.2):
            a = 1.0 - z - l
            if a < 0.2:
                continue
            grid.append((a, z, l))

    best = None
    for a, z, l in grid:
        v = a * A + z * Z + l * L
        f, sims = fitness(v, target, FIT_SENTENCES,
                          key=("grid", round(a, 2), round(z, 2), round(l, 2)))
        tag = ""
        if best is None or f > best[0]:
            best = (f, (a, z, l), v)
            tag = " *"
        print(f"a={a:.2f} z={z:.2f} l={l:.2f}  fit={f:.4f}  sims={sims}{tag}")

    f, (a, z, l), v = best
    print(f"\nBEST grid point: af_nova={a:.2f} zm_yunxia={z:.2f} "
          f"bf_lily={l:.2f}  fit={f:.4f}")
    hf, hs = fitness(v, target, HOLDOUT_SENTENCES)
    print(f"holdout {hf:.4f} sims={hs}")
    torch.save(v, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
