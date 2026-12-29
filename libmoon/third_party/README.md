# Third-party source notices

LibMOON's project license is MIT. The following files retain notices for
identified upstream implementations. `sources.json` pins the inspected upstream
commits, license URLs and hashes; it identifies the license evidence snapshot,
not the exact historical commit from which LibMOON originally derived code.

| Local component | Upstream implementation | Preserved notice |
|---|---|---|
| `solver/gradient/methods/core/min_norm_solvers_numpy.py` | [Ozan Sener's MultiObjectiveOptimization](https://github.com/isl-org/MultiObjectiveOptimization) | `MultiObjectiveOptimization-LICENSE.txt`, MIT, Copyright 2018 Ozan Sener |
| `solver/gradient/methods/epo_solver.py` | [Debabrata Mahapatra's EPOSearch](https://github.com/dbmptr/EPOSearch), `multiMNIST/epo_lp.py` | `EPOSearch-LICENSE.txt`, MIT, Copyright 2020 Debabrata Mahapatra |
| `solver/mobo/utils/lhs.py` | [pyDOE2](https://github.com/clicumu/pyDOE2), `pyDOE2/doe_lhs.py` | `pyDOE2-LICENSE.txt`, BSD-3-Clause, Copyright 2014 Abraham D. Lee; 2018 Rickard Sjögren & Daniel Svensson |
| `solver/gradient/methods/core/pcgrad_core.py` | [Tianhe Yu's PCGrad](https://github.com/tianheyu927/PCGrad), `PCGrad_tf.py` | `PCGrad-LICENSE.txt`, MIT, Copyright 2020 Tianhe Yu; PyTorch shared-gradient adaptation and differences documented in `docs/PCGRAD.md` |
| `solver/gradient/methods/core/famo_core.py` | [Bo Liu's FAMO](https://github.com/Cranial-XIX/FAMO), `famo.py` | `FAMO-LICENSE.txt`, MIT, Copyright 2023 Bo Liu; loss/state integration and shared-only clipping documented in `docs/FAMO.md` |
| `solver/gradient/methods/core/fairgrad_core.py` | [OptMN-Lab's FairGrad](https://github.com/OptMN-Lab/FairGrad), supervised `methods/weight_methods.py` | `FairGrad-LICENSE.txt`, MIT, Copyright 2024 OptMN-Lab; raw-Gram solve and shared/private semantics documented in `docs/FAIRGRAD.md` |

The source comments identify these implementations. LibMOON's numerical and
interface changes are described separately in the project documentation.
These notices accompany both the wheel and source distribution.

The PG-MORL source-task adapter and bundled source/runtime XML derive from
`mit-gfx/PGMORL` at commit `71fd9ac1128ca129de4a7c8725d5f650e329379f`.
`PGMORL-LICENSE.txt` preserves its MIT notice. The asset provenance JSON
records source identities and modern MuJoCo compiler migrations. The fixed
preference PPO application is independently implemented and is distinct from
the author's population method.

The modern Swimmer adapter follows the vector-reward convention of
MO-Gymnasium at commit `0de7086e0c8227f5c9b874d493661d7a8ac539ee`;
`MO-Gymnasium-LICENSE.txt` preserves its MIT notice. The runtime simulator and
assets come from the optional Gymnasium/MuJoCo installation. The original
`mujoco-py` runtime is not bundled.

The private Speed Reducer check uses the GPL-3.0-or-later RE35 file supplied in
MOBO-OSD, without copying that file into this distribution. The upstream root
MIT notice does not replace that file's own header.
# CAGrad supervised adapter

`solver/gradient/methods/core/cagrad_core.py` adapts the NYUv2 supervised CAGrad
rule at Cranial-XIX/CAGrad commit `dc3d48152b6196945cfd56144879b9d42353b095`.
Copyright (c) 2022 Bo Liu; MIT text is in `CAGrad-LICENSE.txt`. The three-task
dual is generalized to the actual task count, with author sum-loss shared
transport and unweighted private gradients. See `sources.json` for file hashes.


Nash-MTL and SDMGrad supervised image adapters preserve the source MIT notices
in `NashMTL-LICENSE.txt` and `SDMGrad-LICENSE.txt`. Their pinned sources and
explicit adaptations are recorded in `sources.json` and `docs/UNIFIED_IMAGE_METHODS.md`.

## pymoo evolutionary algorithms

The default `backend="pymoo"` in `libmoon.solver.moea.solve_moea` calls the installed
[pymoo algorithms](https://github.com/anyoptimization/pymoo/tree/0.6.2/pymoo/algorithms/moo).
Credit for those implementations belongs to Julian Blank, Kalyanmoy Deb and
the pymoo contributors. The dependency retains its [Apache 2.0 license](https://github.com/anyoptimization/pymoo/blob/0.6.2/LICENSE).
LibMOON distributes the adapters and does not vendor pymoo. The separate
`backend="libmoon"` implements the 13 methods independently from the original publications.

Please cite Julian Blank and Kalyanmoy Deb, “pymoo: Multi-Objective Optimization in Python,”
*IEEE Access* 8 (2020), 89497–89509, [doi:10.1109/ACCESS.2020.2990567](https://doi.org/10.1109/ACCESS.2020.2990567),
alongside the original method. The repository's [algorithm catalog](../../docs/MOEA_CATALOG.md)
links each paper, class and source file and includes BibTeX.

## MOBO-OSD

Please cite Lam Ngo, Huong Ha, Jeffrey Chan and Hongyu Zhang,
[MOBO-OSD: Batch Multi-Objective Bayesian Optimization via Orthogonal Search Directions](https://papers.neurips.cc/paper_files/paper/2025/hash/18e780ccbd60697ea4a0184f1e680660-Abstract-Conference.html),
*NeurIPS* 38 (2025). LibMOON implements the method using NumPy and SciPy.
The [authors' implementation](https://github.com/LamNgo1/mobo-osd/tree/114195634070ba3e111f9b25c5edd041c8c78398)
informed the solver settings, search directions and experiment design.

```text
MIT License

Copyright (c) 2025 Lam Ngo et al.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
