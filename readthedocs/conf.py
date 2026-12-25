"""Build the LibMOON+ manual without importing any solver backends."""

project = "LibMOON+"
author = "Xiaoyuan Zhang and contributors"
copyright = "2024–2026, " + author
release = "0.2.2 (development)"
language = "en"
root_doc = "index"
source_suffix = ".rst"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
html_theme = "sphinx_rtd_theme"
html_theme_options = {"navigation_depth": 3, "titles_only": False}
html_static_path = ["_static"]
html_css_files = ["libmoon.css"]
html_title = "LibMOON+ documentation"
html_use_index = False
highlight_language = "python"
