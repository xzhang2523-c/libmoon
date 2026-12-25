"""Sphinx builds the documentation directly from a LibMOON checkout."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manual import generate

project = "LibMOON+"
author = "Xiaoyuan Zhang and contributors"
copyright = "2024–∞, " + author
release = "0.2.2 (development)"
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
html_title = "LibMOON+ documentation"
html_use_index = False
highlight_language = "python"

def setup(app):
    generate()
