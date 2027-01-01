# Contributing to LibMOON+

The maintained source is [xzhang2523-c/libmoon](https://github.com/xzhang2523-c/libmoon).
The original [LibMOON repository](https://github.com/xzhang2523/libmoon)
is useful for historical experiments. The paper calls the library LibMOON.
LibMOON+ is the maintained project, `libmoon` is the Python import and
[PyPI distribution](https://pypi.org/project/libmoon/). The
[manual](https://libmoondocs.readthedocs.io/en/latest/) may track a different
revision. Always report the commit, archive digest and runtime.

## Smallest useful contribution

1. Pick an [algorithm](.github/ISSUE_TEMPLATE/algorithm.md),
   [problem](.github/ISSUE_TEMPLATE/problem.md) or
   [reproduction](.github/ISSUE_TEMPLATE/reproduction.md) template.
   Include a minimal runnable example and the failing numerical quantity.
2. Work in a branch and install the checkout in an isolated environment.
   Install a compatible PyTorch build first, then run
   `python -m pip install ".[dev,mobo-modern,value-only-ea]" -c constraints/cpu-tested.txt`.
3. Add an independent test. For a custom decision gradient, first try
   [register_method](docs/GRADIENT_API.md#add-a-method). No fork of the
   optimization loop is needed. Include a small CPU case, a boundary case
   and a failure case. Gate hardware-specific tests on actual availability.
4. Run `python -m pytest -q` and `python -m ruff check libmoon tests scripts examples`.
   Follow [packaging and installed tests](docs/TESTING.md). Bump the
   candidate version for package changes and describe any migration.
5. Open a change for review. Include the exact commands, versions, seed and
   expected tolerances. A green check does not authorize publication.

## Scientific review

Cite a primary source and equation or identify a library-specific variant.
Record upstream revisions and licensing obligations for reused code.
Describe input semantics, feasible region, normalization, optimization rule,
stopping tests and any fallback. Keep failed and infeasible runs in the
denominator. State the reference point, budget, device and hardware timing
boundary. Use [the evidence levels](docs/GRADIENT_EVIDENCE.md) narrowly.

Authors can use the reproduction template to attest that a particular
commit matches their reference or describe a discrepancy. Include author
review only when an attributable public record exists. Supply links to
redistributable inputs or checksums and retrieval instructions. Do not
upload personal datasets, access tokens or credentials.
