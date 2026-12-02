"""textkit: small text utilities (synthetic demo library for the EvalBench coding benchmark)."""

from textkit.duration import format_duration, parse_duration
from textkit.slug import slugify
from textkit.stats import word_counts

__all__ = ["format_duration", "parse_duration", "slugify", "word_counts"]
__version__ = "0.1.0"
