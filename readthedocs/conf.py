"""Sphinx builds the documentation directly from a LibMOON checkout."""
import os
from pathlib import Path
from runpy import run_path
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manual import generate

project = "LibMOON+"
author = "Xiaoyuan Zhang and contributors"
copyright = "2024–∞, " + author
release = run_path(str(Path(__file__).resolve().parents[1] / "libmoon" / "_version.py"))["__version__"]
language = "en"
root_doc = "index"
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
extensions = ["myst_parser", "sphinx.ext.mathjax"]
myst_enable_extensions = ["dollarmath"]
myst_heading_anchors = 5
myst_dmath_allow_digits = True
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "README.md"]
html_theme = "sphinx_rtd_theme"
html_theme_options = {"navigation_depth": 4, "titles_only": False}
html_static_path = ["_static"]
html_css_files = ["libmoon.css"]
html_title = "LibMOON+"
html_baseurl = (os.getenv("READTHEDOCS_CANONICAL_URL") or
                "https://libmoondocs.readthedocs.io/en/latest/").rstrip("/") + "/"
html_use_index = False
highlight_language = "python"

def canonical_url(app, name):
    # Read the Docs serves the homepage at the version root.
    path = "" if name == app.config.root_doc else app.builder.get_target_uri(name)
    return app.config.html_baseurl + path


def page_context(app, name, template, context, doctree):
    if name == "start/zh":
        context["language"] = "zh-CN"
    if name in app.env.found_docs:
        context["pageurl"] = canonical_url(app, name)


def write_sitemap(app, exception):
    if exception is not None or app.builder.name != "html":
        return
    urls = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    for name in sorted(app.env.found_docs):
        node = ET.SubElement(urls, "url")
        ET.SubElement(node, "loc").text = canonical_url(app, name)
    ET.indent(urls)
    ET.ElementTree(urls).write(Path(app.outdir) / "sitemap.xml", encoding="utf-8",
                               xml_declaration=True)


def setup(app):
    generate()
    app.connect("html-page-context", page_context)
    app.connect("build-finished", write_sitemap)
