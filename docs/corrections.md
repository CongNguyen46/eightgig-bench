# Corrections

Changes made to published figures, or to how they are worked out, after a real run.

## 2026-12-26: GPU memory in use before the start

**Affected:** Neutrino-2, run `2026-12-26-neutrino-2-68b69c`, only the "before start" and "added" figures.

**What was wrong:** the runner saved the memory in use the first time a run was started and never updated it. This run was
started three times. The first start did not reach the questions, and had 1,200 MiB in use. The other two had 883 and
880 MiB.

**What changed:** the table now takes the figure from `memory.csv`, for the start that reached the peak.

"Before start" goes from 1.2 to 0.9 GiB. "Added" is the peak minus that figure, so it goes up by about 0.3 GiB.

**What did not change:** the questions, answers, scores, speed, peak and "does not fit" result. The saved answers, memory
log and manifest were not edited. `manifest.json` still holds the first figure as `idle_bytes`.
