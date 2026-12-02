import py_compile
import sys
import zipfile
from unittest.mock import patch

import pytest

from turboscan.executor.executor import HyperExecutor


class TestHyperExecutor:
    def test_execute_flow(self, tmp_path) -> None:
        """Test the full execution pipeline (Audit -> Optimize -> JIT -> Run)."""

        script_file = tmp_path / "script.py"
        script_file.write_text("print('hello')", encoding="utf-8")

        with patch(
            "turboscan.executor.executor.HyperAuditor"
        ) as MockAuditor, patch(
            "turboscan.executor.executor.HyperBoost"
        ), patch("turboscan.executor.executor.JITInjector") as MockJIT, patch(
            "turboscan.executor.executor.HyperAutoParallelizer"
        ) as MockParallelizer, patch(
            "turboscan.executor.executor.NUMBA_AVAIL", True
        ):
            MockAuditor.return_value.run.return_value = (0, 0)

            executor = HyperExecutor(
                str(script_file), audit_first=True, optimize=True
            )
            executor.execute()

            MockAuditor.assert_called()
            MockParallelizer.return_value.visit.assert_called()
            MockJIT.return_value.inject.assert_called()

    def test_execute_stops_on_audit_failure(self, tmp_path) -> None:
        """Should exit if audit finds errors and user says 'n'."""

        script_file = tmp_path / "bad_script.py"
        script_file.touch()

        with patch(
            "turboscan.executor.executor.HyperAuditor"
        ) as MockAuditor, patch("builtins.input", return_value="n"), patch(
            "turboscan.executor.executor.RICH_AVAIL", False
        ):
            MockAuditor.return_value.run.return_value = (5, 0)

            executor = HyperExecutor(str(script_file), audit_first=True)

            with pytest.raises(SystemExit) as excinfo:
                executor.execute()

            assert excinfo.value.code == 1


class TestScriptExitCode:
    def _run(self, tmp_path, source):
        script_file = tmp_path / "script.py"
        script_file.write_text(source, encoding="utf-8")
        executor = HyperExecutor(
            str(script_file), audit_first=False, optimize=False
        )
        executor.execute()

    def test_success_does_not_exit(self, tmp_path) -> None:
        self._run(tmp_path, "x = 1")

    def test_sys_exit_zero_and_none_do_not_fail(self, tmp_path) -> None:
        self._run(tmp_path, "import sys\nsys.exit(0)")
        self._run(tmp_path, "import sys\nsys.exit()")

    def test_sys_exit_code_is_propagated(self, tmp_path) -> None:
        with pytest.raises(SystemExit) as excinfo:
            self._run(tmp_path, "import sys\nsys.exit(3)")
        assert excinfo.value.code == 3

    def test_sys_exit_message_prints_and_exits_one(
        self, tmp_path, capsys
    ) -> None:
        with pytest.raises(SystemExit) as excinfo:
            self._run(tmp_path, "import sys\nsys.exit('bad input')")
        assert excinfo.value.code == 1
        assert "bad input" in capsys.readouterr().err

    def test_unhandled_exception_exits_one(self, tmp_path, capsys) -> None:
        with pytest.raises(SystemExit) as excinfo:
            self._run(tmp_path, "raise RuntimeError('boom')")
        assert excinfo.value.code == 1
        assert "boom" in capsys.readouterr().err

    def test_keyboard_interrupt_exits_130(self, tmp_path) -> None:
        with pytest.raises(SystemExit) as excinfo:
            self._run(tmp_path, "raise KeyboardInterrupt")
        assert excinfo.value.code == 130


class TestScriptPathChecks:
    def test_directory_is_rejected(self, tmp_path, capsys) -> None:
        with patch("turboscan.executor.executor.RICH_AVAIL", False):
            executor = HyperExecutor(str(tmp_path), audit_first=False)
            with pytest.raises(SystemExit) as excinfo:
                executor.execute()
        assert excinfo.value.code == 1
        assert "is not a file" in capsys.readouterr().out

    def test_unreadable_file_is_rejected(self, tmp_path, capsys) -> None:
        script_file = tmp_path / "script.py"
        script_file.write_text("print('hello')", encoding="utf-8")
        with patch("turboscan.executor.executor.RICH_AVAIL", False), patch(
            "turboscan.executor.executor.open",
            side_effect=PermissionError(13, "Permission denied"),
            create=True,
        ):
            executor = HyperExecutor(str(script_file), audit_first=False)
            with pytest.raises(SystemExit) as excinfo:
                executor.execute()
        assert excinfo.value.code == 1
        out = capsys.readouterr().out
        assert "Cannot read" in out
        assert "Permission denied" in out


class TestOptimizedExecution:
    def test_jit_function_with_object_argument_runs(
        self, tmp_path, capsys
    ) -> None:
        script_file = tmp_path / "script.py"
        script_file.write_text(
            "class P:\n"
            "    def __init__(self, x):\n"
            "        self.x = x\n"
            "def norm(p):\n"
            "    return p.x * p.x + p.x * 2 + 1\n"
            "print(norm(P(3)))\n",
            encoding="utf-8",
        )
        executor = HyperExecutor(str(script_file), audit_first=False)
        executor.execute()
        assert "16" in capsys.readouterr().out


class TestNonUtf8Targets:
    def _execute(self, path) -> None:
        with patch("turboscan.executor.executor.RICH_AVAIL", False):
            HyperExecutor(str(path), audit_first=False).execute()

    def test_compiled_bytecode_runs(self, tmp_path, capsys) -> None:
        source = tmp_path / "app.py"
        source.write_text("print('from pyc')\n", encoding="utf-8")
        compiled = tmp_path / "app.pyc"
        py_compile.compile(str(source), cfile=str(compiled), doraise=True)
        self._execute(compiled)
        assert "from pyc" in capsys.readouterr().out

    def test_pyc_for_other_python_is_rejected(self, tmp_path, capsys) -> None:
        compiled = tmp_path / "app.pyc"
        compiled.write_bytes(b"\x00\x00\r\n" + b"\x00" * 12)
        with pytest.raises(SystemExit) as excinfo:
            self._execute(compiled)
        assert excinfo.value.code == 1
        assert "another Python version" in capsys.readouterr().out

    def test_zip_application_runs(self, tmp_path, capsys) -> None:
        archive = tmp_path / "app.pyz"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("__main__.py", "print('from zip')\n")
        self._execute(archive)
        assert "from zip" in capsys.readouterr().out

    def test_coding_declaration_is_honored(self, tmp_path, capsys) -> None:
        script = tmp_path / "script.py"
        script.write_bytes(
            "# -*- coding: cp1255 -*-\nprint('שלום')\n".encode("cp1255")
        )
        self._execute(script)
        assert "שלום" in capsys.readouterr().out


class TestRunModule:
    @pytest.fixture
    def project(self, tmp_path, monkeypatch):
        pkg = tmp_path / "demo_turbo_pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "helper.py").write_text("VALUE = 42\n", encoding="utf-8")
        (pkg / "__main__.py").write_text(
            "import sys\n"
            "from .helper import VALUE\n"
            "print('pkg', __name__, __package__, VALUE, sys.argv[1:])\n",
            encoding="utf-8",
        )
        (tmp_path / "demo_turbo_mod.py").write_text(
            "print('mod', __name__, __package__)\n", encoding="utf-8"
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.setattr(sys, "argv", ["placeholder", "x", "y"])
        yield tmp_path
        for name in list(sys.modules):
            if name.startswith(("demo_turbo_pkg", "demo_turbo_mod")):
                del sys.modules[name]

    def _execute(self, name) -> None:
        with patch("turboscan.executor.executor.RICH_AVAIL", False):
            HyperExecutor(name, audit_first=False, as_module=True).execute()

    def test_package_runs_its_main_with_relative_imports(
        self, project, capsys
    ) -> None:
        self._execute("demo_turbo_pkg")
        out = capsys.readouterr().out
        assert "pkg __main__ demo_turbo_pkg 42 ['x', 'y']" in out
        assert sys.argv[0] == str(project / "demo_turbo_pkg" / "__main__.py")

    def test_plain_module_runs_as_main(self, project, capsys) -> None:
        self._execute("demo_turbo_mod")
        assert "mod __main__ " in capsys.readouterr().out

    def test_unknown_module_is_rejected(self, project, capsys) -> None:
        with pytest.raises(SystemExit) as excinfo:
            self._execute("demo_turbo_missing")
        assert excinfo.value.code == 1
        assert "No module named 'demo_turbo_missing'" in capsys.readouterr().out

    def test_package_without_main_is_rejected(self, project, capsys) -> None:
        (project / "demo_turbo_pkg" / "__main__.py").unlink()
        with pytest.raises(SystemExit) as excinfo:
            self._execute("demo_turbo_pkg")
        assert excinfo.value.code == 1
        assert "cannot be directly executed" in capsys.readouterr().out
