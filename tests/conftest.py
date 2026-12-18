"""Test setup: swap the model layer for a fake, so tests need no API key, no Ollama and no network.

This must run before anything imports src.llm. The fake keeps the real
src/llm/settings.py reachable, because src/config.py reads it.
"""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _no_model(*args, **kwargs):
    raise RuntimeError("a test called a real model: patch generate in the module under test")


_fake = types.ModuleType("src.llm")
_fake.__path__ = [str(ROOT / "src" / "llm")]
_fake.generate = _no_model
_fake.get_embeddings = _no_model
sys.modules["src.llm"] = _fake
