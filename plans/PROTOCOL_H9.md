# H9 protocol — coordinate-only branch and continued training (frozen 2026-11-24, before any H9 training)
Motivation: formal reviews r1–r3 (Codex) repeatedly ask (i) whether the excess loss is specific to the Fourier features or to the added coordinate branch, (ii) whether weak checkpoints / excess loss are stages of an insufficient training budget.
Machine/code: ws7000, ~/pcpe_retrain, identical code/data/split as H7. No model is excluded. Test data are never used for selection.

## H9a coordinate-only branch ("co")
- Variant: PCPE branch with gcte_pcpe_fourier_dim=0: same radius normalization, same Linear projection to d_model, same injection into both attention streams; input = normalized coordinates (3-D) only, no sinusoids.
- Seeds 6301–6305 (same as H7 ON, so arms share seed values), 120 epochs, same schedule; eval as H7 (6 conditions × inference seeds 901–903).
- Primary Q9a: D = ΔS_co − ΔS_ON at 35.9 mm (gaussrms_phoxi), fresh H7 ON as reference; two-sided Welch 95% CI, α=0.05, single test. Positive D = co loses less than ON (Fourier features carry part of the loss).
- Secondary (unadjusted, descriptive): E_co = ΔS_OFF − ΔS_co at all 5 levels; clean S_co vs ON/OFF; paired-by-seed sensitivity for D.
- Interpretation rules fixed now: D>0 with CI excluding 0 → evidence that sinusoidal features contribute; CI including 0 → branch-level attribution only (no equivalence claim).

## H9b continued training ("cont")
- The 10 fresh H7 ON and OFF models continue from their epoch-119 state (last.pth: weights, optimizer, RNG) for 60 more epochs at constant LR 1e-5 (= eta_min reached at end of original cosine schedule). Validation every 5 epochs; final checkpoint = minimum validation mean ADD(-S) over all 180 epochs (original best retained if never improved).
- Eval as H7.
- Primary Q9b: E_cont at 35.9 mm (ΔS_OFF − ΔS_ON after continuation), Welch 95% CI; compared descriptively with the H7 E (18.4 pp). Pre-stated reading: if the excess loss were an artefact of under-training it should shrink markedly; persistence → the fixed-budget restriction is not the main explanation.
- Secondary (descriptive): per-model clean S before/after; number of weak models (clean S < 85%); seed SD of clean S; saturation (share of clean confidences ≥0.99, H8 mech_eval, seed 901) and ΔS at 16 mm per model; whether weak models leave the weak regime.
Reported regardless of outcome.
