"""Turn versioned notes, reports, Python examples and declarations into Sphinx pages.

No imports from libmoon and no execution of examples. All generated pages are
disposable. Links to implementation files identify the checkout used in the build.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote

from methods import render_methods
from records import render_records

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "catalog"
GITHUB = "https://github.com/" + os.getenv("GITHUB_REPOSITORY", "xzhang2523-c/libmoon")
GENERATED = set()
README = (ROOT / "README.md").read_text(encoding="utf8")
NOTES = sorted(p for group in ("academic", "docs", "results")
               for p in (ROOT / group).rglob("*.md"))
EXAMPLES = sorted((ROOT / "examples").rglob("*.py"))


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "main"


REV = revision()


def github(p, line=None):
    path = ROOT / p
    kind = "tree" if path.is_dir() else "blob"
    suffix = f"#L{line}" if line else ""
    return f"{GITHUB}/{kind}/{REV}/{path.relative_to(ROOT).as_posix()}{suffix}"


def relative(p, folder):
    return Path(os.path.relpath(p, folder)).as_posix()


def emit(name, text):
    out = OUT / (name + ".md")
    out.parent.mkdir(parents=True, exist_ok=True)
    content = text.strip() + "\n"
    if not out.exists() or out.read_text(encoding="utf8") != content:
        out.write_text(content, encoding="utf8")
    GENERATED.add(out)


def tree(names, caption="", hidden=False):
    extra = (f":caption: {caption}\n" if caption else "") + (":hidden:\n" if hidden else "")
    return "\n\n```{toctree}\n:maxdepth: 1\n" + extra + "\n" + "\n".join(names) + "\n```\n"


def page_for(p):
    return OUT / p.relative_to(ROOT).with_suffix(".md")


def sync_links(s, original, dest):
    """Resolve repository-relative links even on the deeper generated pages."""
    def replace(match):
        label, link = match.groups()
        url, sep, frag = link.partition("#")
        if url.startswith("LOCAL_METHOD/"):
            return label + "(../methods/" + url.split("/", 1)[1] + ")"
        if not url or re.match(r"^(?:[a-z]+:|/)", url):
            return match[0]
        target = (original.parent / unquote(url)).resolve()
        if not target.is_relative_to(ROOT):
            raise ValueError(f"Path outside repository: {original} -> {url}")
        if target.is_dir() and (target / "README.md").is_file():
            target /= "README.md"
        if label.startswith("!"):
            return f"{label}({relative(target, dest.parent)})"
        if target == ROOT / "results/mtl/README.md" and frag in {
            "validation", "heldout", "image", "grouped-cifar-100", "gpi-ls-interactions-summed-over-three-seeds"
        }:
            path = relative(OUT / "results/records.md", dest.parent)
        elif target in NOTES or target in EXAMPLES:
            path = relative(page_for(target), dest.parent)
        elif target == ROOT / "README.md":
            slug = "metrics" if frag == "metric-formulas" else "overview"
            path = relative(OUT / f"project/{slug}.md", dest.parent)
            if slug == "metrics":
                frag = sep = ""
        elif target.is_file() and target.suffix.lower() in {".csv", ".npz", ".json", ".pdf"}:
            title = label.strip("[]").replace("`", "")
            return "{download}`" + title + " <" + relative(target, dest.parent) + ">`"
        else:
            path = github(target)
        return f"{label}({path}{sep}{frag})"
    # Only rewrite prose. Commands and code samples must retain their literal paths.
    pieces = re.split(r"(^```[^\n]*\n.*?^```[ \t]*$)", s, flags=re.M | re.S)
    for i in range(0, len(pieces), 2):
        pieces[i] = re.sub(r"(!?\[[^\]\n]+?\])\(([^()\s]+)\)", replace, pieces[i])
    return "".join(pieces)


def update_factory(s, name):
    # These two historical notes are also in the checksummed source distribution.
    # Keep their experiment records intact while documenting the active signature.
    if name in {"API_REFERENCE", "PROBLEM_CATALOG"}:
        s = s.replace("get_problem(problem_name, n_var=10)",
                      "get_problem(problem_name, n_var=None, *, n_obj=None)")
        s = re.sub(r"The factory does not accept `n_obj`\..*?retain their own dimensions\.",
                   "Set `n_obj` for DTLZ1–4 or MaF1. Without it the standard variable-size "
                   "problems default to ten variables. Engineering problems keep fixed dimensions.",
                   s, flags=re.S)
        s = s.replace("; it does not accept `n_obj`.", ". DTLZ1–4 and MaF1 accept an explicit "
                      "objective count. `ManyObjective` defaults to DTLZ2 with five objectives.")
        s = s.replace("Names are case-sensitive.", "Names are case-sensitive on the default path.")
        s = s.replace("Direct construction allows the explicit DTLZ2 objective count shown here.",
                      "The factory also accepts `get_problem(\"DTLZ2\", n_var=10, n_obj=2)`.")
    return s


def group_for(p):
    key = p.stem.lower()
    groups = [
        ("Image and tabular learning", "cifar|mnist|multifashion|tabular|adult|image|predict|classifier"),
        ("Control and policy evaluation", "morl|gpi_ls"),
        ("Multi-objective evolutionary algorithms", "moea"),
        ("Bayesian and value-only optimization", "mobo|qlog|value_only|zero|re_value"),
        ("Gradient methods and neural training", "mgda|epo|pcgrad|fairgrad|nash|famo|neural|lp_|dominance|most|spread|synthetic"),
        ("Preference models and offline design", "psl|preference|domoo|hv2"),
    ]
    return next((title for title, pattern in groups if re.search(pattern, key)), "Core workflows and validation")


def grouped_index(folder, title, pages, intro):
    out = f"# {title}\n\n{intro}\n"
    groups = defaultdict(list)
    for p in pages:
        groups[group_for(p)].append(p.relative_to(ROOT / folder).with_suffix("").as_posix())
    for group, names in sorted(groups.items()):
        out += tree(names, group)
    emit(folder + "/index", out)


def write_notes():
    for p in NOTES:
        content = update_factory(p.read_text(encoding="utf8"), p.stem)
        content = content.replace("### Reading the curves", "## Reading the curves")
        content = content.replace("```\nminimize_d", "```text\nminimize_d")
        s = sync_links(content, p, page_for(p))
        emit(p.relative_to(ROOT).with_suffix("").as_posix(),
             s + f"\n\n[Repository note at `{REV[:7]}`]({github(p)})")
    grouped_index("docs", "Technical guides", [p for p in NOTES if p.parts[-2] == "docs"],
                  "Start with [supported workflows](SUPPORTED_USER_WORKFLOWS.md) and "
                  "[software evidence](CURRENT_SOFTWARE_EVIDENCE.md). Dates and test budgets "
                  "in each guide identify the original study.")
    for folder, title, intro in (
        ("academic", "Mathematical foundations", "The original Chinese notes derive the objectives "
         "and update rules. [Browse by algorithm](../methods/index.md) for the interface and paper."),
        ("results", "Full experiment reports", "Compare methods within a common evaluation protocol. "
         "The individual reports give budgets, uncertainty measures and reproduction commands."),
    ):
        pages = [p.relative_to(ROOT / folder).with_suffix("").as_posix() for p in NOTES
                 if p.is_relative_to(ROOT / folder)]
        if folder == "results":
            pages.insert(0, "records")
        emit(folder + "/index", f"# {title}\n\n{intro}" + tree(sorted(pages, key=lambda p: p != "README")))


def write_project():
    header, other = README.split("## Supported solvers and problems", 1)
    _, metrics = other.split("## Metric formulas", 1)
    metrics, rest = metrics.split("## Install the bundled wheel", 1)
    bench = other.split("## Metric formulas", 1)[0]
    # Keep the paper links and add a local route for every algorithm.
    def local_method(m):
        name, paper = m.groups()
        page = "offline-spread" if name == "Offline SPREAD" else paper
        return f"[{name}](LOCAL_METHOD/{page}.md) [↗][paper-{paper}]"
    bench = re.sub(r"\[([^\]]+)\]\[paper-([^]]+)\]", local_method, bench)
    bench = re.sub(r"<picture>.*?</picture>", "![Solver and problem families](docs/figures/overview/solvers.svg)",
                   bench, flags=re.S)
    intro = header[header.index("LibMOON+ is a PyTorch library"):].split("For collaboration")[0]
    rest, credit = rest.split("## Contact", 1)
    overview = "# Library overview\n\n" + intro
    body = "## Supported solvers and problems\n\nSelect a method for its interface and derivation. The adjacent ↗ opens the paper." + bench + "\n## Install the bundled wheel" + rest
    project = OUT / "project/overview.md"
    emit("project/overview", sync_links(overview, ROOT / "README.md", project)
         + "\n[Browse the algorithm directory](../methods/index.md)\n\n"
         + sync_links(body, ROOT / "README.md", project))
    emit("project/metrics", "# Metric formulas\n\n" + sync_links(metrics.strip(), ROOT / "README.md", project)
         + "\n\n[Metric API](../../apis/Libmoon_metric.rst) · [VLMOP2 plots](../../gallery/pareto.rst)")
    contact, citation = credit.split("## Citation", 1)
    contact = contact.split("**QQ group**")[0].strip()
    emit("project/citation", "# Citation and contact\n\n" + citation.strip()
         + "\n\n## Contact\n\n" + contact + "\n\n### QQ group\n\n"
         "```{image} ../../../img/qq_group.jpg\n:alt: LibMOON QQ group QR code\n:width: 200px\n```\n\n"
         "## Star History\n\n"
         '<a href="https://www.star-history.com/#xzhang2523-c/libmoon&amp;Date">Interactive star history</a>'
         f" · [GitHub stargazers]({GITHUB}/stargazers)\n\n[MIT license]({github('LICENSE')})")


@lru_cache(None)
def parse(path):
    return ast.parse(path.read_text(encoding="utf8"), filename=str(path))


def declarations(path):
    return [n for n in parse(path).body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and not n.name.startswith("_")]


def signature(node):
    name = node.name
    if isinstance(node, ast.ClassDef):
        node = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if node is None:
            return "class " + name
    args = ast.unparse(node.args)
    if node.name == "__init__":
        args = re.sub(r"^self(?:, )?", "", args)
    return name + "(" + args + ")"


def api_page(p):
    return "api/" + ".".join(p.relative_to(ROOT).with_suffix("").parts)


def write_api():
    groups = defaultdict(list)
    for path in sorted((ROOT / "libmoon").rglob("*.py")):
        parts = path.relative_to(ROOT).parts
        if set(parts) & {"manual_tester", "auto_tester", "third_party"}:
            continue
        entries = declarations(path)
        if not entries:
            continue
        page = api_page(path)
        module = page.split("/", 1)[1]
        group = ".".join(parts[:3] if parts[1] == "solver" and len(parts) >= 4 else parts[:2])
        groups[group].append(page[4:])
        content = f"# {module}\n\n[Python implementation]({github(path)})\n"
        for item in entries:
            content += f"\n## {item.name}\n\n[Source, line {item.lineno}]({github(path, item.lineno)})\n\n"
            sigs = [signature(item)]
            if isinstance(item, ast.ClassDef):
                sigs.extend(signature(m) for m in item.body
                            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("_"))
            content += "```text\n" + "\n".join(sigs) + "\n```\n"
            doc = ast.get_docstring(item)
            if doc:
                content += "\n" + "\n".join("> " + row for row in doc.splitlines()) + "\n"
        emit(page, content)
    intro = ("# Python module index\n\nSignatures come from the Python source at "
             f"[`{REV[:7]}`]({GITHUB}/tree/{REV}). The index includes named definitions "
             "in implementation modules. Inherited methods and package re-exports are omitted. "
             "For supported import paths and return values use the "
             "[solver guide](../../apis/Libmoon_solver.rst).\n")
    for group, names in sorted(groups.items()):
        intro += tree(names, group)
    emit("api/index", intro)


def write_examples():
    references = {p: p.read_text(encoding="utf8") for p in NOTES}
    for p in EXAMPLES:
        dest = page_for(p)
        linked = [n for n, text in references.items() if p.name in text]
        intro = (ast.get_docstring(parse(p)) or "").split("\n\n")[0]
        src = relative(p, dest.parent)
        text = f"# {p.name}\n\n{intro}\n\n" + "{download}`Download Python source <" + src + ">`"
        text += f" · [GitHub]({github(p)})\n\n"
        if linked:
            text += "## Workflows and prerequisites\n\n" + "\n".join(
                f"- [{n.relative_to(ROOT)}]({relative(page_for(n), dest.parent)})" for n in linked)
        flags = sorted({arg.value for call in ast.walk(parse(p)) if isinstance(call, ast.Call)
                        and getattr(call.func, "attr", "") == "add_argument" for arg in call.args
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--")})
        if flags:
            text += "\n\n## Command-line options\n\n" + " · ".join(f"`{opt}`" for opt in flags)
        text += "\n\n## Source code\n\n```{literalinclude} " + src + "\n:language: python\n:linenos:\n```\n"
        emit(dest.relative_to(OUT).with_suffix("").as_posix(), text)
    grouped_index("examples", "Example scripts", EXAMPLES,
                  "Run the scripts from the checkout root after [installation](../../start/Installation.rst). "
                  "Each page includes the Python file, its options and related workflow notes. "
                  "Start with [the CPU example](../../start/Quick_start.rst).")


def generate():
    GENERATED.clear()
    write_notes()
    render_records(ROOT, emit)
    write_project()
    write_examples()
    write_api()
    render_methods(ROOT, README, emit, tree, github, declarations, signature, sync_links)
    # Remove only previously generated Markdown pages when a source disappears.
    manifest = OUT / ".generated"
    if manifest.exists():
        for name in manifest.read_text(encoding="utf8").splitlines():
            old = OUT / name
            if old.suffix == ".md" and old.resolve().is_relative_to(OUT) and old not in GENERATED:
                old.unlink(missing_ok=True)
    manifest.write_text("".join(str(p.relative_to(OUT)) + "\n" for p in sorted(GENERATED)), encoding="utf8")
