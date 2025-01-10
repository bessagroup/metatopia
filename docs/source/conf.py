# Configuration file for the Sphinx documentation builder.
import os
import sys


# -- Project information -----------------------------------------------------
project = 'metatopia'
copyright = '2025, Igor Kuszczak'
author = 'Igor Kuszczak'
version = '0.0.2'
release = '0.0.2'

# -- General configuration ---------------------------------------------------
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'myst_nb',
    'sphinx_copybutton',
    'sphinx_book_theme',
]

# -- Options for HTML output -------------------------------------------------
html_theme = 'sphinx_book_theme'
html_static_path = ['_static']
html_css_files = ['style.css']
html_js_files = ['theme-switch.js']

# Logo configuration
html_logo = '_static/metatopia_logo.svg'

html_theme_options = {
    'repository_url': 'https://github.com/bessagroup/metatopia',
    'use_repository_button': True,
    'logo_only': True,
    'show_toc_level': 2
}

# Source mappings
source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'myst-nb',
}

# Autosummary settings
autosummary_generate = True