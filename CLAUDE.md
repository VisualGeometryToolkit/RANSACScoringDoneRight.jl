# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

RANSACScoringDoneRight: scale-free marginal RANSAC scoring, as an
implementation of VisualGeometryToolkitCore's contracts. The Student-t + uniform
marginal scorer itself (`StudentTUniformScoring`, its sort-and-sweep, workspace,
label priors and supplied half-width) is VisualGeometryToolkitCore's (moved there
2026-11-11); this package extends it by dispatch — the outlier models that
estimate the support (on Core's estimated-support hooks) and its grids — and
implements the scoring contract for its loss-width baselines and the
pool-selection contract (`select_on_grid!` over its CPU/GPU grid families:
the marginal, the loss-width baselines, `LossSpec`, `ScaleMarginal`, and the
grid of VisualGeometryToolkitEstimation's SIMFIT++). It depends on
VisualGeometryToolkitCore and on VisualGeometryToolkitEstimation for SIMFIT++
alone (`SimFitPP`, `PoolSelection`; never re-exported), never on
LocalOptimizationDoneRight or VisualGeometryToolkitEval.
Problem-agnostic: problems implement VisualGeometryToolkitCore's
`AbstractConstraintProblem`, and the Student-t scorer, the posterior-weighting
toolkit, the width axes and the MSAC/RANSAC baseline scorers are
VisualGeometryToolkitCore's. Its defaults of record are `configs/default.toml`,
read only through `_config_default`.
The repository has two halves, like LocalOptimizationDoneRight's: the
registered package (`src/`, `test/`, `docs/`) and the research project
`neurips2026/` — the NeurIPS 2026 paper, its figure drivers, configs of record,
the REPRODUCE.md asset index and its own environment (a DrWatson project that
devs this package by path; see `neurips2026/CLAUDE.md`). Since 0.9.0 the project
is out of the workspace: it reproduces with the released 0.8.x (`v0.8.3`) and the
Core 0.13 stack until its paper re-run. The package never
depends on the project; paper material (drivers, studies, write-ups, stored
results) never goes in `src/`.

## Testing

ReTestItems (`test/*_tests.jl`, one item per file):
`Pkg.test(; test_args = ["select_on_grid"])` filters items by name. Check the reported
total: 0 tests means nothing matched. The research project's suite is separate:
`cd neurips2026 && julia --project=. test/runtests.jl`, from a v0.8.3 checkout
(neurips2026 is pinned to RSDR 0.8.x; at this branch's HEAD it does not resolve).

## Git Commit Conventions

- **NEVER** add "Co-Authored-By: Claude" or similar AI attribution to commit messages
- **NEVER** add "🤖 Generated with Claude Code" or similar footers
- Write clean, concise commit messages focused on the change itself

## Stack Conventions

The conventions every stack package follows — naming and the estimator verbs,
signatures, data arguments, coordinate frames and normalization ("frame in =
frame out"), pixel origins, bearings, Jacobians, units and the stack
contracts — live ONCE, in VisualGeometryToolkitCore's `conventions/` folder
(`conventions/README.md` indexes it). Read them before changing code here.
This file carries no copy of them, only how they land in this package. Where
the folder is:

- in a checkout of the stack's monorepo: `../VisualGeometryToolkitCore/conventions/`
  (the root CLAUDE.md imports it);
- in VisualGeometryToolkitCore's own repository: `conventions/`;
- from Julia, the installed copy: `VisualGeometryToolkitCore.conventions_dir()`, i.e.
  `joinpath(pkgdir(VisualGeometryToolkitCore), "conventions")`.

The agent-docs test checks that this file points there and holds no copy.

## Coordinate Frames and Normalization

The rule is the stack's (`conventions/frames.md`); how it lands here:

### The pool frame here

The pool record is VisualGeometryToolkitCore's `PoolPair` (`VisualGeometryToolkitCore.Pools`):
correspondences and models in `NormalizedImageFrame`, the maps its `source_map`/
`destination_map`, the two sides of `pool_normalization(pair)` (VGC also builds the
pool frame of two image sizes there). The residual matrix is NOT in the record:
every pool scorer here takes the record AND its `num_points × num_models`
Float32 matrix `R` in the same unit — VGC's `best_pool_model!(ws, scoring, pair, R)`
(a scorer at its width), `precompute_pair(pair, R)`,
`stage_ig_shared_from_pairs(pairs, residuals)` — and never opens a file. Every
scorer width on pool data (the outlier half-width, the loss width, every
`grid_evaluate` grid, the `SimFitPP` bounds, `POOL_FRAME_R_MAX`) is in that
frame's unit and says so. `POOL_FRAME_R_MAX = 1` is a declared outlier-support
constant in that unit, the one every tuned constant was cross-validated with.
`pixel_residuals(pair)` is the one exit to pixels: the image-plane Sampson of
the stored models, from the light record alone (it never reads `R`, so it does
not depend on the stored residual kind — tangent Sampson for E pools).
