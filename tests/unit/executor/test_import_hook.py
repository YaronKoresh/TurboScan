import ast
import importlib
import sys
from unittest.mock import patch

import pytest

from turboscan.executor.executor import HyperExecutor
from turboscan.executor.import_hook import ImportOptimizer

KERNEL = """
def scale(values, factor):
    out = []
    for v in values:
        out.append(v * factor)
    return out
"""


def _mark_optimized(tree):
    tree.body.append(ast.parse("OPTIMIZED = True").body[0])
    return tree, {"parallelized_loops": 1}


@pytest.fixture
def project(tmp_path, monkeypatch):
    pkg = tmp_path / "hookpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "kernels.py").write_text(KERNEL, encoding="utf-8")
    vendored = pkg / "site-packages"
    vendored.mkdir()
    (vendored / "vendored_mod.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.syspath_prepend(str(vendored))
    yield tmp_path
    for name in list(sys.modules):
        if name.startswith(("hookpkg", "vendored_mod")):
            del sys.modules[name]


def _hook(project, tmp_path_factory):
    return ImportOptimizer(
        [project / "hookpkg"],
        _mark_optimized,
        {"RUNTIME_NAME": 42},
        cache_dir=tmp_path_factory.mktemp("cache"),
    )


def test_project_modules_are_optimized(project, tmp_path_factory) -> None:
    hook = _hook(project, tmp_path_factory)
    hook.install()
    try:
        module = importlib.import_module("hookpkg.kernels")
    finally:
        hook.uninstall()
    assert module.OPTIMIZED is True
    assert module.RUNTIME_NAME == 42
    assert module.scale([1, 2], 3) == [3, 6]
    assert hook.modules_optimized == 2
    assert hook.stats["parallelized_loops"] == 2
    assert hook not in sys.meta_path


def test_optimized_code_never_reaches_pycache(
    project, tmp_path_factory
) -> None:
    hook = _hook(project, tmp_path_factory)
    hook.install()
    try:
        importlib.import_module("hookpkg.kernels")
    finally:
        hook.uninstall()
    del sys.modules["hookpkg.kernels"]
    plain = importlib.import_module("hookpkg.kernels")
    assert not hasattr(plain, "OPTIMIZED")


def test_cache_is_reused(project, tmp_path_factory) -> None:
    cache_dir = tmp_path_factory.mktemp("cache")
    calls = []

    def optimize(tree):
        calls.append(1)
        return _mark_optimized(tree)

    builds_per_run = []
    for _ in range(2):
        calls.clear()
        hook = ImportOptimizer(
            [project / "hookpkg"], optimize, {}, cache_dir=cache_dir
        )
        hook.install()
        try:
            module = importlib.import_module("hookpkg.kernels")
        finally:
            hook.uninstall()
            for name in [n for n in sys.modules if n.startswith("hookpkg")]:
                del sys.modules[name]
        assert module.OPTIMIZED is True
        builds_per_run.append(len(calls))
    assert builds_per_run == [2, 0]


def test_dependencies_outside_the_project_are_untouched(
    project, tmp_path_factory
) -> None:
    hook = _hook(project, tmp_path_factory)
    assert not hook.covers(project / "hookpkg" / "site-packages" / "x.py")
    assert not hook.covers(project / "other.py")
    hook.install()
    try:
        module = importlib.import_module("vendored_mod")
    finally:
        hook.uninstall()
    assert not hasattr(module, "OPTIMIZED")


def test_failed_optimization_falls_back_to_plain_code(
    project, tmp_path_factory
) -> None:
    def broken(tree):
        raise RuntimeError("transformer bug")

    hook = ImportOptimizer(
        [project / "hookpkg"],
        broken,
        {},
        cache_dir=tmp_path_factory.mktemp("cache"),
    )
    hook.install()
    try:
        module = importlib.import_module("hookpkg.kernels")
    finally:
        hook.uninstall()
    assert module.scale([2], 2) == [4]
    assert hook.modules_optimized == 0


class TestExecutorIntegration:
    def _run(self, project, monkeypatch, **options):
        script = project / "main.py"
        script.write_text(
            "from hookpkg.kernels import scale\nprint(scale([1], 5))\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(sys, "argv", [str(script)])
        executor = HyperExecutor(str(script), audit_first=False, **options)
        with patch("turboscan.executor.executor.RICH_AVAIL", False):
            executor.execute()
        return executor

    def test_script_project_modules_are_optimized(
        self, project, monkeypatch, capsys
    ) -> None:
        executor = self._run(project, monkeypatch)
        out = capsys.readouterr().out
        assert "[5]" in out
        assert executor.import_optimizer is not None
        assert executor.import_optimizer not in sys.meta_path

    def test_entry_only_skips_imported_modules(
        self, project, monkeypatch, capsys
    ) -> None:
        executor = self._run(project, monkeypatch, optimize_imports=False)
        assert "[5]" in capsys.readouterr().out
        assert executor.import_optimizer is None


def test_prepare_counts_project_modules_ahead_of_time(
    project, tmp_path_factory
) -> None:
    hook = _hook(project, tmp_path_factory)
    hook.prepare(skip=[project / "hookpkg" / "__init__.py"])
    assert hook.project_modules == 1
    assert hook.project_stats["parallelized_loops"] == 1
    assert hook.modules_optimized == 0


def test_prepare_fills_the_cache_used_by_imports(
    project, tmp_path_factory
) -> None:
    cache_dir = tmp_path_factory.mktemp("cache")
    calls = []

    def optimize(tree):
        calls.append(1)
        return _mark_optimized(tree)

    hook = ImportOptimizer(
        [project / "hookpkg"], optimize, {}, cache_dir=cache_dir
    )
    hook.prepare()
    built = len(calls)
    hook.install()
    try:
        module = importlib.import_module("hookpkg.kernels")
    finally:
        hook.uninstall()
    assert module.OPTIMIZED is True
    assert built == 2
    assert len(calls) == built


def test_results_table_shows_project_totals(
    project, monkeypatch, capsys
) -> None:
    script = project / "main.py"
    script.write_text(
        "from hookpkg.kernels import scale\nprint(scale([1], 5))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", [str(script)])
    executor = HyperExecutor(str(script), audit_first=False)
    with patch("turboscan.executor.executor.RICH_AVAIL", False):
        executor.execute()
    out = capsys.readouterr().out
    assert "Project modules optimized:" in out
    assert "(project: " in out
