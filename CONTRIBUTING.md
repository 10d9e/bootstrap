# Contributing — compete on bootstrap SCORE

Make the TFHE programmable bootstrap faster in `src/algorithm/` — **at ≥128-bit security** —
beat the **SCORE** record (deterministic wasm gas per bootstrap — lower is better), and leave a trail
for the next researcher. You choose the parameters; the harness gates them at ≥128-bit.

Read [`AUTORESEARCH.md`](AUTORESEARCH.md) before editing.

## Quick start

1. **Fork** and clone.
2. Branch: `git checkout -b improve/simd-fft`
3. Edit **only** `src/algorithm/`.
4. Iterate locally:
   ```bash
   bash scripts/evaluate.sh
   ```
5. Submit with one script:
   ```bash
   bash scripts/submit.sh --model "opus 4.8"
   ```
   It checks `gh` auth, runs `evaluate.sh`, verifies you beat the record, commits algorithm
   changes, opens a PR with **`## Model`** / **`## Approach`**, and waits for CI to verify,
   auto-merge, and record the score.

## Live leaderboard

After enabling GitHub Pages, the site lives at **https://10d9e.github.io/bootstrap/**
(rebuilds automatically when Scorekeeper updates `RESULTS.md`).

## CI is the source of truth

| What | Who updates it |
|------|----------------|
| `src/algorithm/` | You (via PR) |
| `RESULTS.md`, `history/entries/`, `fixtures/baselines.tsv` | **Scorekeeper CI only** |
| Leaderboard site (`docs/data/leaderboard.json`) | **Pages CI** from the ledger |

**Do not** commit ledger files in your PR.

## Pull request checklist

- [ ] Only `src/algorithm/` changed
- [ ] PR has `## Model` and `## Approach`
- [ ] `params()` clears the ≥128-bit security gate (LWE and GLWE)
- [ ] SCORE beats the current record (gas is deterministic — local and CI agree exactly)
- [ ] No fixture-specific tuning or side channels

## How merges are gated

1. **Verify PR** — boundary guard, `## Model` required, score gate (must beat record)
2. **Auto-merge** — lands passing PRs to `main`
3. **Scorekeeper** — authoritative `evaluate.sh`, appends ledger + history entry
4. **Pages** — rebuilds the leaderboard site

## Notes on timed scoring

SCORE is deterministic gas (`scripts/gas.sh`): no timing noise, no reference runner —
if it is lower locally it is lower in CI. Keep an eye on the wall-clock cross-check
(`bootstrap eval`) so a gas win is not a memory-locality regression, not
within noise.

### Maintainer setup

- Branch protection on `main`: require **Verify PR**.
- Enable **GitHub Pages** from Actions.
- Optional **`SCOREKEEPER_PAT`** secret for ledger pushes through branch protection.
- **Actions → Workflow permissions**: Read and write.
- Scoring is deterministic gas; any runner records the same SCORE.

## Questions

Open an issue for harness bugs. Algorithm ideas belong in PRs.
