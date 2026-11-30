"""paperclip-crew: a small multi-agent crew for the Paperclip orchestrator."""

from .agent import RunContext, run_once
from .client import Conflict, PaperclipClient
from .llm import LLM, OpenAICompatibleLLM, TemplateLLM
from .roles import ROLES, Role

__all__ = [
    "PaperclipClient", "Conflict", "RunContext", "run_once",
    "LLM", "TemplateLLM", "OpenAICompatibleLLM", "ROLES", "Role",
]
__version__ = "0.1.0"
