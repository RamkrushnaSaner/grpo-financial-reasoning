"""tools/mutation_test.py reintroduces historical bugs by text replacement. When
the code around a bug is rewritten, its original text stops matching and the
mutation is reported STALE, but only when the slow mutation run is made. This
check is fast, so a refactor that silently retires a mutation fails the suite."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIS = "tests/test_mutations.py::test_every_mutation_still_applies"


def _mutations():
    spec = importlib.util.spec_from_file_location("mutation_test",
                                                  ROOT / "tools" / "mutation_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_mutation_still_applies():
    stale = [(name, rel, (ROOT / rel).read_text().count(old))
             for name, rel, old, _ in _mutations().MUTATIONS
             if (ROOT / rel).read_text().count(old) != 1]
    assert not stale, stale


def test_mutation_runs_exclude_this_check():
    """In a mutated copy this check fails by construction, which would mark every
    mutation caught whatever the real tests do."""
    assert THIS in _mutations().PYTEST_ARGS
