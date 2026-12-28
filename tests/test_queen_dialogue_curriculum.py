#!/usr/bin/env python3
"""Regression tests for QUEEN's deterministic original curriculum."""
from __future__ import annotations
import importlib.util
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "tools" / "queen_dialogue_curriculum.py"
spec = importlib.util.spec_from_file_location("queen_dialogue_curriculum", MODULE)
assert spec and spec.loader
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def main() -> None:
    first = module.build_examples()
    second = module.build_examples()
    assert first == second, "curriculum generation must be deterministic"
    assert len(first) >= 100, f"expected at least 100 examples, got {len(first)}"
    joined = "\n".join(first).lower()
    for marker in ("привет", "контекст", "ответ:", "решение:", "уточни", "искусственный интеллект"):
        assert marker in joined, f"missing curriculum coverage: {marker}"
    assert len(first) == len(set(first)), "curriculum contains duplicate examples"
    print(f"QUEEN_DIALOGUE_CURRICULUM_TEST=PASS examples={len(first)}")

if __name__ == "__main__":
    main()
