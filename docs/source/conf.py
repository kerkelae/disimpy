# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.

import os
import sys
from importlib import metadata

sys.path.insert(0, os.path.abspath(".."))


# -- Project information -----------------------------------------------------

project = "Disimpy"
copyright = " Leevi Kerkelä"
author = "Leevi Kerkelä"

# The full version, including alpha/beta/rc tags
release = metadata.version("disimpy")


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "nbsphinx",
]

# Read the Docs has no GPU, so use the stored outputs of the notebooks
nbsphinx_execute = "never"

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    "_build",
    "**.ipynb_checkpoints",
]


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "furo"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

html_logo = "_static/logo.png"

# Read the Docs builds "latest" from main and "stable" from the latest release
docs_version = {"latest": " (development)", "stable": " (stable)"}.get(
    os.environ.get("READTHEDOCS_VERSION"), ""
)

html_theme_options = {
    "announcement": f"{project} v{release} documentation{docs_version}",
    "sidebar_hide_name": True,
}

# Specify master doc so build at read the docs won't fail
master_doc = "index"

# Syntax highlighting
pygments_style = "stata-light"
pygments_dark_style = "stata-dark"

autodoc_default_options = {
    "imported-members": True,
}
