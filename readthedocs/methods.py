"""Map README paper identifiers to code, mathematical sections and validation."""
from collections import defaultdict
import re

from records import load, table, LABELS

# Key, module, definition, runnable example or test, guide, record, interpretation.
# A leading ! denotes a pytest file. A leading @ denotes a Python example.
FAMILIES = {
    "Finite-set optimization": ("finite", "solver.gradient.methods", [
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
        ("svh-psl", "svh", "svh_loss", "@conditional_psl_workflow --rule svh_psl --seed 0 --updates 20 --output build/svh", "guide/psl", "", "Train one predictor over many preferences. For a surrogate version with limited evaluations, see the linked workflow and SVHPSLSolver."),
        ("hypernet", "scripts.psl_comparison.train", "HyperNet", "!psl_comparison", "results/PSL/reproduction", "", "Generate every layer's parameters from the current preference. The comparison script trains one shared generator."),
        ("lorpman", "scripts.psl_comparison.train", "LowRank", "!psl_comparison", "results/PSL/reproduction", "", "Freeze a base model and mix low-rank parameter updates by preference. The comparison uses rank one on the synthetic task and rank eight for images."),
        ("domoo", "domoo", "DOMOO", "@domoo", "DOMOO", "", "Select designs from a preference model trained on a fixed offline table. Keep surrogate predictions separate from measured objectives."),
        ("psl-hv1", "hv1_workflow", "hv1_loss", "!hv1_qlogehvi_no_model", "PSL_HV1_QLOGEHVI", "hv1", "Measure radial progress from a reference point. The per-example training loss differs from the hypervolume of a set."),
        ("psl-hv2", "multimnist_preference_workflow", "hv2_loss", "!hv2_engineering_workflow", "HV2_ENGINEERING", "hv2", "Measure the maximum directional ratio from an ideal point. Verify that the chosen ideal point bounds each loss from below."),
    ]),
    "Offline optimization": ("offline", "solver.offline", [
        ("offline-spread", "spread", "OfflineSPREAD", "@offline_spread", "guide/offline", "", "Fit and freeze the surrogate using the available observations. Selection consumes no new calls to the true objective."),
    ]),
    "Multi-task gradient rules": ("multitask", "solver.gradient.methods.core", [
        ("mgda", "mgda_core", "solve_mgda", "@custom_neural_workflow --method mgda --epochs 2 --output build/mtl-mgda", "CUSTOM_NEURAL_WORKFLOW", "", "Combine task gradients on shared parameters. Define separately how each private head is updated."),
        ("pcgrad", "pcgrad_core", "PCGradCore", "!pcgrad_core", "PCGRAD", "", "Project away conflicting components using the original task gradients as targets. Save the random order state when resuming."),
        ("cagrad", "cagrad_core", "CAGradCore", "!cagrad_capacity", "UNIFIED_IMAGE_METHODS", "", "Constrain the update around the average gradient and improve the worst local task gain."),
        ("fairgrad", "fairgrad_core", "FairGradCore", "!fairgrad_core", "FAIRGRAD", "", "Solve for task weights with an alpha-fair allocation of local gains. Record the gradient clipping policy."),
        ("famo", "famo_core", "FAMOCore", "@custom_neural_workflow --method famo --epochs 2 --output build/mtl-famo", "FAMO", "", "Adapt task weights from changes in loss distances. Save optimizer and task state together."),
        ("nash-mtl", "nash_mtl_core", "NashMTLCore", "!nash_mtl_numerics", "NASH_NUMERICAL_POLICIES", "", "Solve a bargaining problem over shared gradients. The solver policy determines how near-singular systems are handled."),
        ("sdmgrad", "sdmgrad_core", "SDMGradCore", "!sdmgrad_precision", "UNIFIED_IMAGE_METHODS", "", "Use independently sampled task Jacobians in a regularized stochastic direction update."),
    ]),
    "Bayesian optimization": ("black-box", "solver.mobo", [
        (key, "unified_workflow", "run_mobo", example, guide, record, note)
        for key, example, guide, record, note in [
            ("smog", "@smog", "guide/mobo", "", "Transfer information from related tasks with compatible coordinates and objectives. Count target evaluations separately."),
            ("dirhv-ego", "@mobo_bounded_workflow --method dirhvego --initial 6 --budget 12 --batch 2 --output build/dirhv", "MOBO_BOUNDED_WORKFLOW", "dirhvego", "Search for improvement along each direction relative to the observed front."),
            ("psl-dirhv-ei", "!unified_mobo_workflow", "INHERITED_PSL_MOBO_WORKFLOWS", "psldirhvei", "Learn direction-conditioned candidates using directional improvement and select a batch from the candidate set."),
            ("psl-mobo", "!unified_mobo_workflow", "INHERITED_PSL_MOBO_WORKFLOWS", "pslmobo", "Use surrogate predictions to learn a preference-to-design map under a limited evaluation budget."),
            ("qlogehvi", "!qlogehvi_real_backend_contract", "PSL_HV1_QLOGEHVI", "qlogehvi", "Optimize a log formulation of joint expected hypervolume improvement for a batch."),
            ("qlognparego", "!qlognparego_workflow", "QLOGNPAREGO", "qlognparego", "Use randomized scalarization and a logarithmic acquisition for noisy observations."),
        ]
    ]),
    "Zeroth-order and value-only search": ("black-box", "solver", [
        ("es-ls", "zeroth_order", "ZerothOrderMOO", "@zeroth_order_workflow --method ls --directions 8 --updates 10 --query-budget 171 --output build/es-ls.json", "ZEROTH_ORDER_WORKFLOW", "", "Estimate the objective Jacobian with paired probes and apply fixed weights."),
        ("es-mgda", "zeroth_order", "ZerothOrderMOO", "@zeroth_order_workflow --method mgda --directions 8 --updates 10 --query-budget 171 --output build/es-mgda.json", "ZEROTH_ORDER_WORKFLOW", "", "Solve the minimum-norm combination on a Jacobian estimated from paired probes."),
        ("sobol", "value_only_ea", "run_value_only", "!value_only_ea", "VALUE_ONLY_EA", "sobol", "Generate low-discrepancy designs inside a box. Use the same query budget as the adaptive policies."),
    ]),
    "Multi-objective evolutionary algorithms": ("black-box", "solver", [
        ("nsga-ii", "moea.solver", "solve_moea", "!value_only_ea", "VALUE_ONLY_EA", "", "Rank parents and offspring by dominance and retain diversity with crowding distance."),
        ("moea-d", "moea.solver", "solve_moea", "!value_only_ea", "VALUE_ONLY_EA", "", "Optimize a set of scalar subproblems and update nearby weights under a shared query budget."),
        ("moea-d-pfl", "moea.moead_pfl", "MOEAD_PFL", "!legacy_solver_entries -k moead_pfl", "VALUE_ONLY_EA", "", "Learn the shape of the front to adjust decomposition directions. This separate implementation has its own population loop."),
        ("sms-emoa", "moea.solver", "solve_moea", "@moea --output build/moea", "VALUE_ONLY_EA", "", "Generate one offspring at a time and remove the smallest hypervolume contributor in the last front."),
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
(W_1(p),b_1(p),\ldots,W_L(p),b_L(p)) = \operatorname{unpack}(H_\theta(p)).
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
    note = root / f"academic/{group}.md"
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
    if key in {"hypernet", "lorpman"}:
        text += "\n\n[Six-seed hypervolume, loss plots and mapping curves](../results/PSL/README.md)"
    if key in {"es-ls", "es-mgda", "sobol"}:
        text += "\n\n[Query histories and returned solutions](../results/zero-order/README.md)"
    if key in {"dirhv-ego", "psl-mobo", "psl-dirhv-ei"}:
        text += "\n\n[Hypervolume curves and reference-point sensitivity](../../results/mobo.rst)"
    if key in {"ls", "tche", "epo", "pmgda", "smoothtche", "cosmos"}:
        text += "\n\n[VLMOP2 conditional predictions and scores](../results/PSL/README.md#vlmop2)"
    if key in {"mgda", "pcgrad", "ls"}:
        text += "\n\n[CPU multi-task experiments](../results/mtl/CPU_BASELINES.md)"
    if key in {"nsga-ii", "moea-d", "sms-emoa"}:
        text += "\n\n[Five-seed evolutionary search comparison](../results/moea/README.md)"
    if key in {"nsga-ii", "moea-d", "sobol"}:
        text += "\n\n{download}`Value-only runs <../../../results/mtl/value_only.json>`"
    if key in {"hypernet", "lorpman"}:
        text += "\n\n![Preference mappings averaged over six runs](../../../results/PSL/figures/mapping.png)"
    elif key in {"es-ls", "es-mgda", "sobol"}:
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
                    "invagg", "qlognparego", "es-ls", "es-mgda", "moea-d-pfl"} else "Paper"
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
            option = {"run_mobo": record, "run_value_only": "sobol",
                      "solve_moea": {"nsga-ii": "nsga2", "moea-d": "moead", "sms-emoa": "smsemoa"}.get(key), "ZerothOrderMOO": key[3:]}.get(symbol)
            if symbol == "run_mobo" and key == "smog":
                option = "smog"
            if option:
                out += f'\nSelect `method="{option}"` for this entry point.\n'
            out += "\n## Run and verify\n\n" + demonstration(code, key, root, github)
            out += f"\n\n## Mathematical formulation\n\n[Full derivation and notation](../academic/{group}.md)\n\n"
            out += derivation(root, group, key, name, sync_links)
            score = evidence(key, record, data)
            if score:
                out += "\n\n## Recorded results\n\n" + score
            out += "\n\n[All comparison reports](../results/index.md) · [Algorithm directory](index.md)"
            emit("methods/" + key, out)
    emit("methods/index", index)
