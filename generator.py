"""Top-level generator shim delegating to `uncertainty_rag.generator`.

Uses fixed `clean_generation`, SQLite atomic caching (replacing O(n^2) JSON rewrite),
and exact input/generated token telemetry.
"""

from uncertainty_rag.generator import SLMGenerator, build_prompt, clean_generation

__all__ = ["SLMGenerator", "build_prompt", "clean_generation"]
