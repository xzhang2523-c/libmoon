"""Map README paper identifiers to code, mathematical sections and validation."""
from collections import defaultdict
import re

from records import load, table, LABELS

# Paper identifier, method ID and search rule in the pymoo catalog.
MOEA_CATALOG = {
    "nsga-iii": ("nsga3", "Spread solutions across reference directions."),
    "u-nsga-iii": ("unsga3", "Use niche-aware tournaments to select parents."),
    "r-nsga-ii": ("rnsga2", "Prefer solutions near aspiration points."),
    "r-nsga-iii": ("rnsga3", "Concentrate reference directions around each target."),
    "spea2": ("spea2", "Balance dominance strength with neighbor density."),
    "rvea": ("rvea", "Adapt reference vectors as objective ranges change."),
    "age-moea": ("agemoea", "Estimate the geometry of the nondominated front."),
    "age-moea2": ("agemoea2", "Estimate distances along a fitted front."),
    "c-taea": ("ctaea", "Use separate convergence and diversity archives for constrained problems."),
    "gde3": ("gde3", "Compare each differential evolution trial with its parent."),
}

# Key, module, definition, runnable example or test, guide, record, interpretation.
# A leading ! denotes a pytest file. A leading @ denotes a Python example.
FAMILIES = {
    "Finite-set optimization": ("finite", "solver.gradient.methods", [
        ("ferero", "ferero_solver", "FEREROSolver", "@ferero", "guide/finite", "", "Solve a quadratic subproblem for each design, with objective order, optional rays and absolute constraints."),
        ("foops", "foops_solver", "FOOPSSolver", "@foops", "guide/finite", "", "Minimize a fixed preference on the weak Pareto set. This independent implementation of Algorithm 1 uses projected gradient descent for both loops."),
        ("pmm", "preference_solver", "PMMSolver", "@preference", "guide/finite", "", "Differentiate a preference through a scalarized optimum and update simplex weights. Use this with smooth, locally invertible weighted Hessians."),
        ("paretom3", "preference_solver", "ParetoM3Solver", "@preference", "guide/finite", "", "Minimize an additional preference loss with two decisions, adaptive simplex weights and moving proximal centers."),
        ("surf", "surf_solver", "SURFSolver", "@surf", "guide/finite", "", "Reallocate scalarization weights according to the measured arc lengths between adjacent solutions on a two-objective front."),
        ("pom", "pom", "select_pom", "@pom", "guide/finite", "", "Select a finite batch by empirical matching probability from posterior draws on a candidate pool. The caller supplies the surrogate draws."),
        ("stch-set", "stch_set", "stch_set_loss", "@stch_set", "guide/finite", "", "Jointly optimize a small set against many objectives using a smoothed maximum of column minima."),
        ("spread", "spread_solver", "SPREADSolver", "@spread", "guide/finite", "", "Guide a population with a conditional denoiser. Compare the archive at equal evaluation cost, including training and line search."),
        ("most", "most_solver", "MosTSolver", "@most", "guide/finite", "", "Use optimal transport to assign objectives across a population. An input preference matrix supplies shape information only."),
        ("pmgda", "pmgda_solver", "PMGDASolver", "@synthetic_workflow --method pmgda --device cpu --output build/pmgda.npz", "METHOD_CONFIGURATION", "pmgda", "Alternate prediction and correction according to the perpendicular distance to a target ray. Report the tolerance and correction coefficient."),
        ("epo", "epo_solver", "EPOSolver", "@synthetic_workflow --method epo --device cpu --output build/epo.npz", "RE37_EPO", "epo", "Balance objective losses relative to a positive ray. Preserve infeasibility reports when summarizing runs."),
        ("mgda-ub", "mgda_solver", "MGDAUBSolver", "@synthetic_workflow --method mgda --device cpu --output build/mgda.npz", "METHOD_CONFIGURATION", "mgdaub", "Find the minimum-norm gradient in the convex hull of the decision gradients. The synthetic solver does not assign a ray to each solution."),
        ("box-mgda", "box_mgda_solver", "BoxMGDASolver", "!box_mgda", "BOX_MGDA", "", "Search for a feasible common descent direction inside a finite box with two objectives."),
        ("hvgrad", "gradhv_solver", "GradHVSolver", "!hv_gradient_oracle", "METHOD_CONFIGURATION", "hvgrad", "Use hypervolume gradients on nondominated layers. Set the reference point before comparing populations."),
        ("moo-svgd", "moosvgd_solver", "MOOSVGDSolver", "!solvers_original", "METHOD_CONFIGURATION", "moosvgd", "Couple particle updates through a kernel. Record the bandwidth, kernel mode and gradient normalization."),
        ("pmtl", "pmtl_solver", "PMTLSolver", "!pmtl_objective_dimensions", "METHOD_CONFIGURATION", "pmtl", "Partition the objective space by direction. First reach a feasible sector, then optimize inside it."),
        ("umod", "umod_solver", "UMODSolver", "!solvers", "guide/finite", "", "Combine reciprocal scalarization and a learned front to redistribute preferences. Short tests exercise the solver interface before any long-horizon preference adjustment."),
        ("random", "random_solver", "RandomSolver", "!solvers", "guide/finite", "random", "Draw and normalize nonnegative gradient weights at each step. Retain the seed for repeatability."),
        ("dominancerefiner", "dominance_refiner", "DominanceRefiner", "!dominance_refiner", "DOMINANCE_REFINEMENT", "", "Refine a two-objective solution in a box. Evaluate each trial before accepting a dominance improvement."),
    ]),
    "Scalarization": ("scalarization", "util", [
        (key, "scalarization", fn, code, "gallery/aggfuns", record, note)
        for key, fn, code, record, note in [
            ("ls", "ls", "LS", "aggls", "Weight each loss linearly. A nonconvex front may have unsupported regions."),
            ("tche", "tche", "Tche", "aggtche", "Minimize the largest weighted gap. The active term determines the direction."),
            ("mtche", "mtche", "mTche", "aggmtche", "Divide each gap by its strictly positive weight. Small weights can amplify gradients."),
            ("smoothtche", "soft_tche", "STche", "aggsmoothtche", "Smooth the maximum of weighted gaps. The temperature controls the contribution of competing objectives."),
            ("soft-mtche", "soft_mtche", "SmTche", "aggsmoothmtche", "Apply a smooth maximum to reciprocal-weighted gaps. Use positive weights."),
            ("aasf", "aasf", "AASF", "", "Add a weighted linear penalty to the smoothed reciprocal maximum."),
            ("pnorm", "pnorm", "PNorm", "", "Measure a weighted gap with a power norm. Fix the scale of each objective before selecting weights."),
            ("pbi", "pbi", "PBI", "aggpbi", "Trade projection along a direction against the perpendicular distance to it."),
            ("cosmos", "cosmos", "COSMOS", "aggcosmos", "Combine a weighted score with directional alignment. The loss vector must have nonzero norm."),
            ("invagg", "invagg", "invagg", "", "Combine positive gaps below an upper reference. Every objective must fall strictly below its reference."),
        ]
    ]),
    "Pareto set learning": ("psl", "solver.psl", [
        ("palora", "palora", "PaLoRA", "@palora", "guide/psl", "", "Mix task-specific low-rank adapters on trainable shared linear or convolutional weights."),
        ("phn-hvvs", "phn_hvvs", "phn_hvvs_loss", "@psl_methods", "guide/psl", "", "Draw a preference in each simplex cell and combine exact hypervolume with a distance penalty. The finite-set example directly optimizes the design rows."),
        ("neural-es", "neural_es", "NeuralES", "@psl_methods", "guide/psl", "", "Learn an autoregressive search distribution from ranked black-box evaluations with blockwise natural gradients."),
        ("mosel", "mosel", "MOSEL", "@psl_methods", "guide/psl", "", "Use a single backward pass to update the representation and the preference alignment network at different rates."),
        ("svh-psl", "svh", "svh_loss", "@conditional_psl_workflow --rule svh_psl --seed 0 --updates 20 --output build/svh", "guide/psl", "", "Train one predictor over many preferences. For a surrogate version with limited evaluations, see the linked workflow and SVHPSLSolver."),
        ("hypernet", "scripts.psl_comparison.train", "HyperNet", "!psl_comparison", "results/PSL/reproduction", "", "Generate every layer's parameters from the current preference. The comparison script trains one shared generator."),
        ("lorpman", "scripts.psl_comparison.train", "LowRank", "!psl_comparison", "results/PSL/reproduction", "", "Freeze a base model and mix low-rank parameter updates by preference. The comparison uses rank one on the synthetic task and rank eight for images."),
        ("domoo", "domoo", "DOMOO", "@domoo", "DOMOO", "", "Select designs from a preference model trained on a fixed offline table. Keep surrogate predictions separate from measured objectives."),
        ("psl-hv1", "hv1_workflow", "hv1_loss", "!hv1_qlogehvi_no_model", "PSL_HV1_QLOGEHVI", "hv1", "Measure radial progress from a reference point. The per-example training loss differs from the hypervolume of a set."),
        ("psl-hv2", "multimnist_preference_workflow", "hv2_loss", "!hv2_engineering_workflow", "HV2_ENGINEERING", "hv2", "Measure the maximum directional ratio from an ideal point. Verify that the chosen ideal point bounds each loss from below."),
    ]),
    "Bilevel MOO": ("bilevel", "solver.bilevel", [
        ("moml", "solvers", "MOMLSolver", "@bilevel", "academic/bilevel", "", "Differentiate through lower gradient steps and take a minimum-norm combination of upper hypergradients."),
        ("morbit", "solvers", "MORBiTSolver", "@morbit", "academic/bilevel", "", "Minimize the largest upper loss with one lower step, implicit hypergradient descent and projected ascent on task weights."),
        ("forum", "solvers", "FORUMSolver", "@bilevel", "academic/bilevel", "", "Use first-order gradients to reduce the lower value gap while balancing the upper objectives."),
        ("wc-mhgd", "solvers", "WCMHGDSolver", "@bilevel", "academic/bilevel", "", "Sweep preferences with implicit hypergradients and a Chebyshev weight subproblem. The lower loss must be strongly convex in the lower variable."),
        ("wc-penalty", "solvers", "WCPenaltySolver", "@bilevel", "academic/bilevel", "", "Penalize lower stationarity and weighted epigraph residuals. Check feasibility for every candidate."),
    ]),
    "Online MOO": ("online", "solver.online", [
        ("omd-tch", "omd_tch", "OMDTCH", "@online_tch --method omd", "guide/online", "", "Update the decision and simplex weights together. Average all observed decisions."),
        ("adaomd-tch", "omd_tch", "AdaOMDTCH", "@online_tch --method adaomd", "guide/online", "", "Redistribute the mass of dominated decisions among nondominated iterates before averaging."),
    ]),
    "Offline optimization": ("offline", "solver.offline", [
        ("pcd", "pcd", "PCD", "@offline_generators", "guide/offline", "", "Train an objective-conditioned denoiser on fixed pairs. Specify target losses or generate targets from the offline fronts."),
        ("paretoflow", "paretoflow", "ParetoFlow", "@offline_generators", "guide/offline", "", "Generate a finite set from a fitted flow, with guidance from an offline predictor and local exchange between neighboring directions."),
        ("offline-spread", "spread", "OfflineSPREAD", "@offline_spread", "guide/offline", "", "Fit and freeze the surrogate using the available observations. Selection consumes no new calls to the true objective."),
    ]),
    "Bayesian optimization": ("black-box", "solver.mobo", [
        (key, "unified_workflow", "run_mobo", example, guide, record, note)
        for key, example, guide, record, note in [
            ("jes", "@mobo_bounded_workflow --method jes --budget 9 --output build/jes", "guide/mobo", "", "Select a batch using joint information gain about Pareto-optimal designs and their objectives."),
            ("stage-bo", "@mobo_bounded_workflow --method stage_bo --output build/stage", "guide/mobo", "", "Target a gap in the sampled Pareto front with adaptive constraints and expected improvement."),
            ("mocobo", "@mobo_bounded_workflow --method mocobo --output build/mocobo", "guide/mobo", "", "Select a small set of designs to cover individual objectives. For two objectives, one center minimizes their sum."),
            ("mobo-osd", "@mobo_osd --budget 24 --output build/osd", "guide/mobo", "", "Use orthogonal search directions to propose a diverse batch of designs. Only physical observations count toward the hypervolume."),
            ("smog", "@smog", "guide/mobo", "", "Transfer information from related tasks with compatible coordinates and objectives. Count target evaluations separately."),
            ("dirhv-ego", "@mobo_bounded_workflow --method dirhvego --initial 6 --budget 12 --batch 2 --output build/dirhv", "MOBO_BOUNDED_WORKFLOW", "dirhvego", "Search for improvement along each direction relative to the observed front."),
            ("psl-dirhv-ei", "!unified_mobo_workflow", "INHERITED_PSL_MOBO_WORKFLOWS", "psldirhvei", "Learn direction-conditioned candidates using directional improvement and select a batch from the candidate set."),
            ("psl-mobo", "!unified_mobo_workflow", "INHERITED_PSL_MOBO_WORKFLOWS", "pslmobo", "Use surrogate predictions to learn a preference-to-design map under a limited evaluation budget."),
            ("qlogehvi", "!qlogehvi_real_backend_contract", "PSL_HV1_QLOGEHVI", "qlogehvi", "Optimize a log formulation of joint expected hypervolume improvement for a batch."),
            ("qlognparego", "!qlognparego_workflow", "QLOGNPAREGO", "qlognparego", "Use randomized scalarization and a logarithmic acquisition for noisy observations."),
        ]
    ]),
    "Zero-order MOO": ("black-box", "solver", [
        ("es-ls", "zeroth_order", "ZerothOrderMOO", "@zeroth_order_workflow --method ls --directions 8 --updates 10 --query-budget 171 --output build/es-ls.json", "ZEROTH_ORDER_WORKFLOW", "", "Estimate the objective Jacobian with paired probes and apply fixed weights."),
        ("es-mgda", "zeroth_order", "ZerothOrderMOO", "@zeroth_order_workflow --method mgda --directions 8 --updates 10 --query-budget 171 --output build/es-mgda.json", "ZEROTH_ORDER_WORKFLOW", "", "Solve the minimum-norm combination on a Jacobian estimated from paired probes."),
        ("nsga-ii", "moea.solver", "solve_moea", "!value_only_ea", "VALUE_ONLY_EA", "", "Rank parents and offspring by dominance and retain diversity with crowding distance."),
        ("moea-d", "moea.solver", "solve_moea", "!value_only_ea", "VALUE_ONLY_EA", "", "Optimize a set of scalar subproblems and update nearby weights under a shared query budget."),
        ("sms-emoa", "moea.solver", "solve_moea", "@moea --output build/moea", "VALUE_ONLY_EA", "", "Generate one offspring at a time and remove the smallest hypervolume contributor in the last front."),
        *((key, "moea.solver", "solve_moea", f"@moea_catalog --method {method}",
           "MOEA_CATALOG", "", summary) for key, (method, summary) in MOEA_CATALOG.items()),
    ]),
    "Reinforcement learning": ("morl", "solver.morl", [
        ("ppo", "ppo", "PreferencePPO", "!morl_ppo", "MORL_ENVIRONMENT_AND_WORKFLOW", "", "Scalarize vector advantages at a fixed preference for each policy. Evaluation reports undiscounted returns."),
        ("pg-morl", "pgmorl_baselines_workflow", "Runner", "!pgmorl_checkpoint_selection_rng", "MORL_BASELINES", "pgmorl", "Select policy and preference pairs using predicted improvement before spending additional interactions."),
        ("morl-d", "morld_workflow", "Runner", "!morl_runner_state_contract", "MORL_BASELINES", "morld", "Train policies for decomposed objectives and exchange information between neighbors."),
        ("capql", "capql_baselines", "CAPQLTraining", "!capql_evaluation_lifecycle", "MORL_BASELINES", "capql", "Train a preference-conditioned actor with vector-valued action values. Evaluate multiple preferences against one actor."),
        ("gpi-ls", "gpils_workflow", "GPILSTraining", "!gpils_workflow", "GPI_LS_WORKFLOW", "gpils", "Use linear support to select new preferences and generalized policy improvement to exploit learned policies."),
    ]),
}


HEADINGS = {
    "mgda-ub": "MGDA 与 MGDA-UB", "es-ls": "ES-LS 和 ES-MGDA",
    "es-mgda": "ES-LS 和 ES-MGDA", "ppo": "固定偏好 PPO",
    "psl-hv1": "HV1", "psl-hv2": "HV2",
}
# These two comparison models are defined directly in the reproduction script.
COMPARISON = {
    "hypernet": r"""The generator takes a two-component preference $p$. Its final projection stacks the parameters of all target layers, then splits and reshapes them for inference.

$$
(W_1(p),b_1(p),\ldots,W_L(p),b_L(p)) = \mathrm{unpack}(H_\theta(p)).
$$

The synthetic network omits biases. Image models include bias vectors.""",
    "lorpman": r"""For each layer the comparison implementation freezes the base weights and interpolates two trainable updates. The coefficient $s$ is the configured scale.

$$
W(p)=W_0+s\sum_{i=1}^2p_iB_i A_i .
$$

The penalty compares the Gram matrix of normalized, flattened updates with the identity. Biases are shared across preferences.""",
}


def derivation(root, group, key, name, sync_links):
    if key in COMPARISON:
        return COMPARISON[key]
    note = root / ("docs/MOEA_CATALOG.md" if key in MOEA_CATALOG else f"academic/{group}.md")
    text = note.read_text(encoding="utf8")
    title = HEADINGS.get(key, name)
    match = re.search(r"^#{2,3} " + re.escape(title) + r"(?: · .*)?$", text, re.M)
    if not match:
        raise ValueError(f"Check formula heading for {name} in {note}")
    section = re.split(r"^#{2,3} ", text[match.end():], maxsplit=1, flags=re.M)[0]
    if key == "svh-psl":
        section = text[match.end():].split("### 断点续训")[0]
    return sync_links(section.strip(), note, root / f"readthedocs/catalog/methods/{key}.md")


def demonstration(code, key, root, github):
    if code.startswith("@"):
        filename, _, options = code[1:].partition(" ")
        file = f"examples/{filename}.py"
        cmd = f"python -I {file} {options}".strip()
        link = f"[Example source and options](../examples/{filename}.md)"
        intro = "Run from the repository root with the dependencies listed in the workflow."
    elif code.startswith("!"):
        filename, _, options = code[1:].partition(" ")
        file = f"tests/test_{filename}.py"
        cmd = f"python -m pytest -q {file} {options}".strip()
        link = f"[Test source]({github(file)}) · [Test environment](../docs/TESTING.md)"
        intro = "Run the repository check in the development environment with the required backends."
    else:
        instruction = (f"Use `{code}` for `agg_name` in the [CPU solver](../../start/Quick_start.rst)."
                       if key != "invagg" else
                       "Use `invagg` only when every loss stays below the fixed upper reference. "
                       "The default ZDT1 starting point violates this condition.")
        return f"""{instruction} To evaluate one loss vector, run

```python
import numpy as np
from libmoon.util.constant import get_agg_func

losses = np.array([[0.2, 0.6]])
weights = np.array([[0.7, 0.3]])
print(get_agg_func("{code}")(losses, weights))
```

[Compare the contours](../../gallery/aggfuns.rst)"""
    if not (root / file).is_file():
        raise FileNotFoundError(file)
    return f"{intro}\n\n```bash\n{cmd}\n```\n\n{link}"


def evidence(key, record, data):
    text = ""
    if record:
        for family, rows in data.items():
            matches = [r for r in rows if r["method"] == record]
            if matches:
                text += f"\n\n### {LABELS.get(family, family)}\n\n" + table(matches)
    if text:
        text = ("Scores follow the stored [evaluation protocols](../docs/EVALUATION_RESULTS.md). "
                "Check the accepted counts and compare only within a common task and protocol." + text)
    if key in {"moml", "forum", "wc-mhgd", "wc-penalty"}:
        text += "\n\n[Pareto fronts and lower-level residuals across six seeds](../results/bilevel/README.md)"
    if key in {"hypernet", "lorpman"}:
        text += "\n\n[Six-seed hypervolume, loss plots and mapping curves](../results/PSL/README.md)"
    if key in {"es-ls", "es-mgda"}:
        text += "\n\n[Query histories and returned solutions](../results/zero-order/README.md)"
    if key in {"stage-bo", "mocobo", "mobo-osd", "jes"}:
        text += "\n\n[Paired convergence curves](../../results/mobo.rst)"
        text += "\n\n![Mean hypervolume gap across five seeds](../../../results/mobo/figures/log-hv-difference.png)"
    if key in {"dirhv-ego", "psl-mobo", "psl-dirhv-ei"}:
        text += "\n\n[Hypervolume curves and reference-point sensitivity](../../results/mobo.rst)"
    if key in {"ls", "tche", "epo", "pmgda", "smoothtche", "cosmos"}:
        text += "\n\n[VLMOP2 conditional predictions and scores](../results/PSL/README.md#vlmop2)"
    if key == "ls":
        text += "\n\n[CPU multi-task experiments](../results/mtl/CPU_BASELINES.md)"
    if key in {"nsga-ii", "moea-d", "sms-emoa"}:
        text += "\n\n[Five-seed evolutionary search comparison](../results/moea/README.md)"
    if key in {"nsga-ii", "moea-d"}:
        text += "\n\n{download}`Value-only runs <../../../results/mtl/value_only.json>`"
    if key in {"hypernet", "lorpman"}:
        text += "\n\n![Preference mappings averaged over six runs](../../../results/PSL/figures/mapping.png)"
    elif key in {"es-ls", "es-mgda"}:
        text += "\n\n![Hypervolume over all queries for two estimators and Sobol](../../../results/zero-order/figures/hv.png)"
    elif key in {"dirhv-ego", "psl-mobo", "psl-dirhv-ei"}:
        text += "\n\n![Mean hypervolume over five seeds against query count](../../../results/mobo/figures/hv-source.png)"
    elif key in {"ls", "tche", "epo", "pmgda", "smoothtche", "cosmos"}:
        text += "\n\n![Conditional predictions for twenty preferences on VLMOP2](../../../docs/figures/vlmop2/psl-solutions.png)"
    elif key == "ppo":
        text += ("\n\n[Preference-conditioned control comparison](../results/morl/README.md)"
                 "\n\n![Six preference directions on Ant and HalfCheetah](../../../results/morl/figures/returns.png)")
    return text.strip()


def render_methods(root, readme, emit, tree, github, declarations, signature, sync_links):
    papers = dict(re.findall(r"^\[paper-([^]]+)\]: (\S+)", readme, re.M))
    names = {paper if name != "Offline SPREAD" else "offline-spread": name
             for name, paper in re.findall(r"\[([^\]]+)\]\[paper-([^]]+)\]", readme)}
    data = defaultdict(list)
    for row in load(root, "groups"):
        data[row["family"]].append(row)
    planned = [row[0] for _, _, rows in FAMILIES.values() for row in rows]
    if len(set(planned)) != len(planned) or set(names) != set(planned):
        raise ValueError(f"Update the README method map: {set(names) ^ set(planned)}")
    index = ("# Algorithm directory\n\nChoose a method for its input requirements. Each page links "
             "the paper to the implementation, the original derivation and an example or repository check. "
             "Tables appear when the checkout contains a matching comparison. "
             "[Read the mathematical notation](../academic/README.md) · "
             "[Compare solver families](../project/overview.md)\n")
    for family, (group, prefix, rows) in FAMILIES.items():
        index += tree([row[0] for row in rows], family)
        for key, module, symbol, code, guide, record, summary in rows:
            name = names[key]
            paper = papers["spread" if key == "offline-spread" else key]
            module = module if module.startswith("scripts.") else "libmoon." + prefix + "." + module
            p = root / (module.replace(".", "/") + ".py")
            node = next(n for n in declarations(p) if n.name == symbol)
            link = github(p, node.lineno)
            guide_path = (f"../../{guide}.rst" if guide.startswith(("guide/", "gallery/"))
                          else f"../{guide}.md" if "/" in guide else f"../docs/{guide}.md")
            ref = "Related work" if key in {"box-mgda", "dominancerefiner", "soft-mtche", "aasf",
                    "invagg", "qlognparego", "es-ls", "es-mgda"} else "Paper"
            out = f"""# {name}

{summary}

[{ref}]({paper}) · [Implementation]({link}) · [Workflow]({guide_path})

## Interface

```text
from {module} import {symbol}

{signature(node)}
```
"""
            if module.startswith("libmoon."):
                out += f"\n[Module signatures](../api/{module}.md)\n"
            else:
                out += "\nUse the repository checkout for this experiment-specific model.\n"
            option = {"run_mobo": record,
                      "solve_moea": {"nsga-ii": "nsga2", "moea-d": "moead", "sms-emoa": "smsemoa"}.get(key), "ZerothOrderMOO": key[3:]}.get(symbol)
            if symbol == "run_mobo" and key in ("smog", "mobo-osd", "stage-bo", "mocobo", "jes"):
                option = key.replace("-", "_")
            if symbol == "solve_moea":
                if key in MOEA_CATALOG:
                    option = MOEA_CATALOG[key][0]
                out += ("\nUse `backend='libmoon'` for native search or `backend='pymoo'` for [pymoo](https://pymoo.org/) (default). "
                        "[Software citation and sources](../docs/MOEA_CATALOG.md#citation)\n")
            if option:
                out += f'\nSelect `method="{option}"` for this entry point.\n'
            out += "\n## Run and verify\n\n" + demonstration(code, key, root, github)
            out += "\n\n## Mathematical formulation\n\n"
            if key not in MOEA_CATALOG:
                out += f"[Full derivation and notation](../academic/{group}.md)\n\n"
            out += derivation(root, group, key, name, sync_links)
            score = evidence(key, record, data)
            if score:
                out += "\n\n## Recorded results\n\n" + score
            out += "\n\n[All comparison reports](../results/index.md) · [Algorithm directory](index.md)"
            emit("methods/" + key, out)
    emit("methods/index", index)
