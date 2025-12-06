"""
Wrapper around the vendored CLIP implementation so downstream modules can call
`hgclip.clip.load` and `hgclip.clip.tokenize`.
"""

from .clip import *  # noqa: F401,F403
