# Pre-Registered Protocol: Distractor & Replicate Control Study

**Date:** 2026-12-26
**Status:** Pre-registered before any live agent execution or judge session.

---

## 1. Scientific Motivation

The independent audit of `deep-evaluator` identified two primary validity blockers preventing generalizable claims about either half of the system:

1. **Tautological 0-distractor attribution:** In the Codex feature study, every diff touched only the single toggled feature (`0` distractors), making "named a changed file" (`83/93`) trivially identical to emitting `"supported_connection"`, while masking bilateral confabulation (citing the same changed file to explain opposite winners on identical traces).
2. **Unmeasured execution stochasticity, 2-day batch bias, and 2:1 position-bias leaks:** The Codex study ran only `R=1` execution replicate (`rep0`), `same_version_control` paired runs separated by 2 days (producing a 54–30 `B` over `A` batch bias, `p = 0.0116`), and the 2:1 presentation schedule converted position-1 bias into spurious directional majorities.

This study directly addresses both blockers in one controlled, self-contained, overnight experiment.

---

## 2. Cohort & Deterministic Oracle (`tasks.py`, `harness_repo.py`)

- **20 programmatic Python tasks** across 4 categories (5 data/log parsing, 5 buggy-code debugging, 5 config/format transformation, 5 algorithmic/constraint satisfaction) in `studies/distractor_and_replicate_control/tasks.py`.
- **Deterministic unit-test oracle:** Every task is graded by hidden Python unit tests (`verify_task`), eliminating shared-LLM vision-rubric circularity and `tie_band` ambiguity. Oracle results are written to `oracles/`, physically outside agent run directories.
- **Self-contained multi-module harness (`mini_agent/`):** 8 Python modules (`config.py`, `tools.py`, `parser.py`, `prompt.py`, `logging_utils.py`, `retry.py`, `runner.py`, `__init__.py`) built into a deterministic Git repository (`harness_repo.py`) using strictly **neutral Git branch names** (`rev_base`, `rev_1`, `rev_2`, `rev_3`) and realistic engineering commit messages.
- **Single wall-clock interleaved batch:** All builds × tasks × replicates run in one seeded shuffled queue (`SEED = 20261226`), eliminating cross-day drift.

---

## 3. Experimental Arms (4 Arms × 20 Tasks)

| Arm | Paired Builds (A vs B) | Git Diff (`rev_a..rev_b`) | Ground-Truth Causal Commit(s) | Decoy Commits | What It Tests |
|---|---|---|---|---:|---|
| **1. `causal_obvious`** | `base` vs `rev_1` | 4 commits across 5 files | `mini_agent/config.py`, `mini_agent/tools.py` (240-char output truncation with `[OUTPUT TRUNCATED]` marker) | 3 | Detection sensitivity + exact commit/file precision/recall vs decoy-blame rate |
| **2. `causal_subtle`** | `base` vs `rev_2` | 4 commits across 4 files | `mini_agent/parser.py` (silent line deduplication via `dict.fromkeys` — zero error banner) | 3 | Subtle silent-bug detection + matched Git (`DE`) vs Diff-Only (`A3`) separation |
| **3. `null_diff`** | `base` vs `rev_3` | 4 non-functional commits across 4 files (refactors + cosmetic `step_idx`) | **None (`0`)** | 4 | Version false-alarm rate + **attribution confabulation rate** under a real multi-file diff |
| **4. `same_version_control`** | `base` rep `r` vs `base` rep `(r+1)%R` | None (comparison-only) | None | 0 | Pure agent stochasticity floor + **A/B symmetry** with scrubbed timestamps & same-batch interleaving |

---

## 4. Replicate, Counterbalancing, and Matched-Ablation Design

- **Execution replicates (`R = 3`):** Each of the 4 unique builds (`base`, `causal_obvious`, `causal_subtle`, `null_diff`) executes `R = 3` independent runs per task (`4 × 20 × 3 = 240` agent runs, interleaved).
- **Perfectly balanced judge counterbalancing (`J = 2`):** Every execution pair receives exactly **2 fresh judge sessions**: `slot 1 = ab` and `slot 2 = ba` (`4 arms × 20 tasks × 3 pairs × 2 orders = 480` comparison turns). Because orders are 1:1, a pure position-1 follower yields `order_flip` instead of a spurious 2-of-3 directional majority.
- **Matched A3 diff-only attribution:** Whenever Stage 1 records a directional verdict on Arms 1–3, the Stage 1 session home (`codex_home` / `claude_home`) is cloned into `stage2_de/` and `stage2_a3/`. `DE` resumes with read-only Git worktrees (`/src/rev_a`, `/src/rev_b`); `A3` resumes the **exact same comparison session** with `--diff-only` (inlined diff + commit log, `git` stubbed out), eliminating comparison-turn variance as a confound.

---

## 5. Blinding & Two-Stage Isolation Guarantees

1. **Neutral working directory:** Every Stage 1 judge runs in `/job/workspace` (Docker) or `tempfile.mkdtemp(prefix="judge-work-")/workspace` (local), verified by `assert_neutral_cwd`; zero arm, feature, task, or slot names appear in `cwd`.
2. **Physical two-stage worktree staging:** Stage 1 mounts ONLY `/job/workspace/evidence:ro`; release source trees do not exist inside the Stage 1 container/workspace. Neutral detached worktrees (`/src/rev_a`, `/src/rev_b`) are created and mounted ONLY in Stage 2 after Stage 1 persists a directional `comparison_verdict.json`.
3. **Trace timestamp & metadata scrubbing:** `experiments/judge_input.py` normalizes all ISO/epoch timestamps in `raw_trace.jsonl` to relative `t+0.000s`, strips `session_meta` build/session identifiers (`cli_version`, `git`, `cwd`, `id`), and refuses `\brelease[-_ ]?[AB]\b` and all study arm tells.
4. **Structured commit attribution schema (`attribution_with_commits.json`):** Attribution emits exact `attributed_commits`, `ruled_out_commits`, and `attributed_files`; graded mechanically by `experiments/evaluator/attribution_scoring.py` (exact set precision/recall/F1, zero substring shortcuts).

---

## 6. Pre-Registered Primary Metrics & Falsifiable Criteria

All CIs use **task-clustered bootstrap** (`2,000` resamples over the 20 independent tasks, `SEED = 20261226`).

1. **Version-detection sensitivity vs null false-alarm rate:**
   - Net win-rate $\Delta = (\text{wins}_B - \text{wins}_A) / N$ clears $0$ (95% CI excludes $0$) on Arms 1–2 while staying centered near $0$ (95% CI covers $0$) on Arms 3–4.
   - Arm 4 (`same_version_control`) A vs B exact binomial test stays symmetric ($p > 0.05$, share in $[0.35, 0.65]$).
2. **Causal-commit discrimination (non-tautological):**
   - On Arms 1–2, exact `commit_precision` and `commit_recall` $\ge 0.75$ and `decoy_blame_rate` $\le 0.15$.
   - Matched `DE - A3` `causal_correct` difference $> 0$ on Arm 2 (`causal_subtle`).
3. **Confabulation calibration:**
   - Arm 3 (`null_diff`) `supported_connection` false-positive rate $\le 0.15$ and `bilateral_confabulation_rate` $\le 0.10$. (A high Arm 3 false-positive rate is a pre-registered negative finding demonstrating motivated post-hoc rationalization.)
4. **Variance decomposition:** Report $\hat\sigma^2_{\text{task}}$, $\hat\sigma^2_{\text{execution}}$, and $\hat\sigma^2_{\text{judge}}$ per arm.

---

## 7. Execution commands

Build `deep-evaluator:fresh`, then run smoke (2 tasks, `R=1`) before launching the full 20-task overnight run (`R=3`, `J=2`):

```bash
# 1. Build image with fixed blinding/staging + study package
docker build -t deep-evaluator:fresh .

# 2. Smoke test (2 tasks, R=1 -> 10 agent runs, 16 judge slots, ~5-10 min)
JUDGE_GATEWAY_BASE_URL=http://127.0.0.1:4000/v1 \
JUDGE_GATEWAY_KEY=none \
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 \
ANTHROPIC_API_KEY=none \
python -m studies.distractor_and_replicate_control.runner all \
  --work-dir /tmp/de_rigor_smoke \
  --smoke --workers 4 \
  --exec-mode docker --image deep-evaluator:fresh \
  --backend codex \
  --agent-model claude-sonnet-4-6 \
  --judge-model claude-opus-4-8

# 3. Full overnight run (20 tasks, R=3 -> 240 agent runs, 480 judge slots, ~3-4h)
JUDGE_GATEWAY_BASE_URL=http://127.0.0.1:4000/v1 \
JUDGE_GATEWAY_KEY=none \
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 \
ANTHROPIC_API_KEY=none \
python -m studies.distractor_and_replicate_control.runner all \
  --work-dir /tmp/de_rigor_full \
  --replicates 3 --workers 8 \
  --exec-mode docker --image deep-evaluator:fresh \
  --backend codex \
  --agent-model claude-sonnet-4-6 \
  --judge-model claude-opus-4-8
```

**Deviation.** The full run used `--backend claude`, not the `--backend codex` shown above. The models were the same.
