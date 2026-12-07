"""specdec: speculative decoding from scratch."""

from .models import CharVocab, LanguageModel, NGramLM
from .sampling import autoregressive_sample
from .speculative import SpecStats, speculative_sample

__all__ = ["CharVocab", "LanguageModel", "NGramLM", "autoregressive_sample", "speculative_sample", "SpecStats"]
__version__ = "0.1.0"
