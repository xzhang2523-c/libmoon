# Changelog

## Unreleased

- Added `problem`, `minimize`, `backward` and gradient method registration.
  [API guide](docs/GRADIENT_API.md)
- Added independent-row and functional Jacobian paths, batched two-objective
  MGDA, device-side Gram construction and an explicit MGDA line search.
- Use `MGDASolver` for synthetic full-gradient MGDA. `MGDAUBSolver` remains
  compatible. Representation weights require `backward(..., method="MGDAUB",
  representation=z)`.
- **Installation change.** Select `.[solvers]` for CVXOPT, CVXPY and ECOS.
  Select `.[plots]` for Seaborn. The development extra includes both.
- Added citation, contribution, compatibility and reproduction guidance.

## 0.3.0.dev1 · development snapshot

- Default step tolerance is off in six gradient constructors. Pass an
  explicit positive tolerance to stop on small updates.
- Unified package versioning, moved archives out of Git, and restored
  source and installed-wheel checks. The historical 0.2.2 archives remain
  available in earlier revisions.
