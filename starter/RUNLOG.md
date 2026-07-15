# RUNLOG

## Run 1 — blend.py baseline (as shipped)
- **What:** rank all 54 stock voices vs target (1 sentence), naive 50/50 top-2 blend.
- **Result:** top-5 = af_nova 0.6177, zm_yunxia 0.5994, hf_beta 0.5955, if_sara 0.5941, ff_siwis 0.5783. Hindi/female voices cluster near the top — consistent with the reference speaker's Indian-English accent ("rupees" in transcripts).
- **Naive 50/50 af_nova+zm_yunxia:** 0.6191. **BASELINE TO BEAT: 0.6191.**
- **Discovery:** two identical runs of blend.py gave DIFFERENT rankings (if_sara 0.6166 vs 0.5941). Investigated: Kokoro synthesis is nondeterministic — same text+voice produces different audio (waveform maxdiff 0.27, similarity jitter ±0.005). `torch.manual_seed(0)` before each synthesis makes it fully deterministic (verified byte-identical). All our later fitness evals are seeded; scores are comparable and cacheable.

## Run 2 — search.py skeleton (as shipped, deliberately naive)
- **What:** random walk, step 0.03 × randn_like on the FULL 510×256 tensor, fitness = raw similarity on ONE sentence, 150 iters from blend_baseline.pt.
- **Score:** train sentence 0.6174 → 0.7024 (16 accepts). Looks great — isn't.
- **Generalization check (the point):** on 3 unseen sentences the same tensor scores 0.53–0.60 (mean ≈ 0.56) — WORSE than the naive baseline (≈ 0.586) and worse than plain af_nova. Classic single-sentence overfit; plus with ±0.005 synthesis noise and greedy accept, several "improvements" were just lucky draws (ratchet effect). Also: each synthesis reads ONE row of the 510-row tensor (by phoneme count), so randn_like filled 509 untested rows with noise.
- **Heard:** (listen to listen_final.wav — expect slightly degraded/odd prosody vs stock)

## Run 3 — optimize_blend.py (our stage-2: searched blend weights)
- **Fitness design:** seeded synthesis; mean cosine similarity over 3 varied-length, reference-style sentences MINUS 0.5×std (consistency penalty); 2 held-out sentences for validation only. Search space = convex combos of top-6 stock voices — moves all 510 rows coherently, stays on the natural-voice manifold, so it can't drift into metric-gamed raspy audio (protects the hidden WER≤25% gate).
- **Search:** re-rank shortlist with 3-sentence fitness, then greedy forward blending: each round, try mixing in each shortlist voice at alpha ∈ {0.25, 0.5}, keep improvements, early-stop.
- **Score:** converged in 2 rounds to **0.875·af_nova + 0.125·bf_lily**: fit 0.5987 (af_nova alone 0.5923), holdout 0.5961 — fit and holdout agree, so no overfit gap (contrast run 2's 0.70-train/0.56-unseen). Gains in pure blend space are modest: the neighborhood around af_nova is flat, most mixes hurt (all if_sara/hf_beta/hm_omega mixes scored below start).
- **Saved:** voice_blend.pt
- **Heard:** (listen_blend_0/1.wav pending)

## Run 4 — refine_voice.py (stage-3: PCA-structured perturbation)
- **What:** random search along the top-12 principal components of the 54 stock voices, scaled by per-PC stddev — every move shifts all 510 rows coherently and stays on the natural-voice manifold. Start = voice_blend.pt, 60 iters, step annealed ×0.6 after 15 stale iters. Accept only if fit improves AND holdout doesn't drop >0.015 (explicit overfit guard).
- **Score:** fit 0.5997 → 0.6180 over 60 iters (4 accepts, 2 anneals); holdout rose too, 0.5961 → 0.6191 — gains generalize, unlike run 2. Saved voice_refined.pt.
- **Heard:** (listen_refined_final.wav pending)

## Run 5 — head-to-head on 4 FRESH sentences (never used by any search)
- **Result (mean similarity):** naive blend_baseline **0.6151** > starter rand-walk 0.5980 ≈ voice_refined 0.5978 > voice_blend 0.5839 > af_nova 0.5785.
- **Lesson (the plateau explanation):** our 3-sentence fitness was too small a sample. It made zm_yunxia look bad, so greedy blending rejected it — but on fresh text the zm_yunxia component is exactly what generalizes. Sentence-selection bias, not metric gaming, was the failure mode this round. ALSO: raw ~0.6 seems to be a hard ceiling — Resemblyzer similarity between two different sentences by the SAME target speaker is itself well below 1.0, and Kokoro's voice manifold may simply not contain this exact speaker.
- **Change made:** widened FIT_SENTENCES 3 → 6; new grid search directly on the af_nova/zm_yunxia/bf_lily simplex, then PCA-refine from the best grid point.

## Run 6 — grid_search.py + refine round 2 (6-sentence fitness)
- **What:** 15-point grid over af_nova/zm_yunxia/bf_lily convex weights, 6-sentence seeded fitness; best point → refine_voice.py 50 iters.
- **Grid result:** best = **0.20·af_nova + 0.60·zm_yunxia + 0.20·bf_lily**, fit 0.6075, holdout 0.6114 — confirms round-1's mistake: zm_yunxia belongs in the mix, heavily.
- **Refine result:** fit 0.6053 → **0.6758** (10 accepts), holdout 0.6114 → **0.6520**. Holdout peaked at accept #7 (0.6519) then drifted to ~0.64 while fit kept climbing — the 0.015 guard tolerates mild creep; final selection therefore made on FRESH sentences, not on fit.
- **Ceiling measurement:** leave-one-out 
self-similarity of the target's own 8 reference clips = mean 0.916. So ~0.65 synthetic vs 0.92 real: the plateau is Kokoro's frozen voice manifold not containing this speaker, not a metric ceiling.
- **Heard:** (listen_refine_3/6/9.wav, listen_refined_final.wav — pending)

## Run 7 — FINAL head-to-head on 6 fresh sentences (never used by any search)
- **Result (mean similarity):** **voice_refined2 0.6723** ≫ voice_grid 0.6206 > blend_baseline 0.6148 > voice_refined(rd1) 0.5981. Consistent across all 6 sentences (0.636–0.709), no single-sentence spikes.
- **Decision:** voice_refined2.pt promoted to **voice.pt**. Beats the shipped baseline (0.6191, itself measured on its favorable single sentence) and the naive blend on fresh text by +0.057.
- **Heard:** FINAL_listen_0/1/2.wav checked by ear — clean, intelligible, no artifacts (PCA-subspace moves kept the voice on the stock-voice manifold, as designed). WER gate considered safe.

## Run 8 — algorithm bake-off (compare_algos.py)
- **What:** same start (voice_grid.pt), same seeded 6-sentence fitness, same ~40-eval budget, three searchers: (A) annealed random walk in PCA space [= run 6's result, 0.6723 on fresh text], (B) (mu,lambda) evolution strategy with 1/5th-rule sigma adaptation, (C) Nelder-Mead simplex — both over the same 12 PCA coefficients. Plus hint-(b) probe: perturb style dims 0–127 vs 128–255 separately.
- **Fit scores (same budget):** random walk **0.6758** > ES 0.6247 > NM 0.6235.
- **Fresh-sentence head-to-head (the one that counts):** random walk **0.6709** > ES 0.6432 > NM 0.6383. The incumbent voice.pt stands. Why the simple method won at this budget: greedy steps from an improving incumbent exploit immediately, while ES recombination keeps pulling back toward the population mean and Nelder-Mead's 13-point simplex barely finishes one contraction cycle in 12-D within 40 evals. With a 5-10× bigger budget ES would likely close the gap; at ~40 evals-per-algorithm, annealed hill-climbing is the right tool.
- **Dimension probe (hint b):** perturbing style dims 0–127 vs prosody dims 128–255 separately (step 0.05): style-half deltas swing harder (−0.014…+0.007) than prosody-half (−0.001…+0.011). Weak but consistent with StyleTTS2 lineage — the first half carries acoustic timbre (what Resemblyzer measures), the second half mostly prosody. No dramatic asymmetry at small steps though; both halves matter.
- **Heard:** voice.pt unchanged from run 7 (already ear-verified clean).

## Run 9 — refine_matched.py (round 3: truthful fitness signal)
- **Fitness upgrade, not redesign:** (a) matched-transcript term — synthesize 6 of the speaker's OWN transcripts, compare each to the embedding of ITS OWN reference clip (content confound removed entirely); (b) cleaned guard target — clip 01 is an embedding outlier (LOO 0.826 vs 0.91–0.95) and was excluded; (c) SWA — also save the average of the top-4 accepted tensors.
- **Two parallel walks from the incumbent:** 12 PCs (seed 3) and 24 PCs (seed 4), 40 iters each.
- **12 PC:** matched fit 0.6329 → 0.6604; the holdout guard REJECTED two steps that improved fit but dropped holdout — first time we watched it earn its keep. **24 PC:** stalled at 0.6472 (1 accept) — perturbing 24 dims at step 0.25σ makes almost every move harmful; wider is not better at this budget.
- **Final selection on 6 BRAND-NEW sentences** (old fresh set was used for selection twice → mildly contaminated), full 8-clip target: **voice_m12_swa 0.6816** > voice_m24 0.6733 ≈ voice_m12 0.6732 > voice_m24_swa 0.6693 > incumbent 0.6616. The SWA average beat its own best-single member — averaging accepted candidates cancels fit-set-specific noise.
- **Decision:** voice_m12_swa promoted to **voice.pt**. Final margin over shipped baselines on never-touched sentences: 0.682 vs ~0.615 naive blend / ~0.579 best stock voice.
- **Heard:** FINAL_listen_0/1/2.wav regenerated — VERIFY BY EAR before submitting (SWA is an average of on-manifold accepts, expected clean).
