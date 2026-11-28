# Contributing

This is a single-author research repository, but the history is kept clean and
readable so that every reported number can be traced back to the commit that
produced it.

## Branch rules

`main` is protected by convention: **never commit or push directly to `main`.**

1. Branch off `main` with a prefixed name:

   | Prefix   | Use                                                |
   | -------- | -------------------------------------------------- |
   | `feat/`  | a new method, dataset loader, or experiment        |
   | `fix/`   | a correction to an existing behaviour              |
   | `docs/`  | README, protocol, dataset provenance               |
   | `chore/` | tooling, license, structure, dependencies          |
   | `test/`  | test-only changes                                  |
   | `exp/`   | throw-away experiment branch (not merged as-is)    |

2. Commit with [Conventional Commits](https://www.conventionalcommits.org/):
   `feat(methods): add fold-wise SMOTE`, `fix(metrics): handle tied scores in PR-AUC`.
3. Merge into `main` with a merge commit so the branch survives in the graph:

   ```bash
   git checkout main
   git merge --no-ff feat/cross-domain-baseline -m "merge: cross-domain baseline suite"
   git push origin main
   ```

4. Delete the branch locally only after the merge commit exists on `main`.

## Definition of done

- `make compile` passes (syntax gate).
- `make test` passes, **and** `make test-numpy-only` passes: every module that is
  not a model backend must import and be testable without `pandas`, `sklearn`,
  `xgboost`, `lightgbm`, or `matplotlib`.
- No raw data, no `results/` CSV, and no credentials enter the commit. Outputs
  are always written as `results/<dataset>_<kind>.csv` so the dataset a number
  belongs to is visible in the filename.
- A change that affects the protocol (splitting, threshold selection,
  preprocessing) updates `docs/PROTOCOL.md` in the same branch.

## Commit identity

Commits are authored under the repository owner's name only. Nothing is
co-authored on behalf of a tool.
