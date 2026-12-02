"""Integrated execution engine with audit, AST optimization, and JIT compilation."""

import ast
import builtins
import importlib.util
import marshal
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    RICH_AVAIL = True
    console = Console()
except ImportError:
    RICH_AVAIL = False
    console = None
try:
    from numba import jit, njit, prange, vectorize

    NUMBA_AVAIL = True
except ImportError:
    NUMBA_AVAIL = False
    njit = jit = vectorize = prange = None
try:
    import cloudpickle

    CLOUDPICKLE_AVAIL = True
except ImportError:
    CLOUDPICKLE_AVAIL = False
from turboscan.ast_transform.parallelizer import HyperAutoParallelizer
from turboscan.auditor.auditor import HyperAuditor
from turboscan.cache.hyper_cache import HYPER_CACHE
from turboscan.execution.hyper_boost import GPU_COUNT, HyperBoost
from turboscan.executor.import_hook import ImportOptimizer
from turboscan.gpu.accelerator import GPU_ACCELERATOR
from turboscan.hardware.config import HARDWARE
from turboscan.jit.injector import JITInjector, safe_njit


class HyperExecutor:
    def __init__(
        self,
        script_path: str,
        audit_first: bool = True,
        optimize: bool = True,
        inject_jit: bool = True,
        as_module: bool = False,
        optimize_imports: bool = True,
    ) -> None:
        self.optimize_imports = optimize_imports
        self.import_optimizer: Optional[ImportOptimizer] = None
        self._entry_optimized = False
        self.module_name: Optional[str] = script_path if as_module else None
        self._module_spec: Any = None
        self._module_code: Any = None
        self.script_path = Path() if as_module else Path(script_path).resolve()
        self.audit_first = audit_first
        self.optimize = optimize
        self.inject_jit = inject_jit
        self.stats = {
            "parallelized_loops": 0,
            "parallelized_tasks": 0,
            "jit_functions": 0,
            "vectorized_functions": 0,
            "audit_errors": 0,
            "audit_warnings": 0,
        }

    def _run_audit(self) -> bool:
        project_root = self.script_path.parent
        auditor = HyperAuditor(
            project_root,
            excludes={
                ".git",
                "node_modules",
                "venv",
                "__pycache__",
                "env",
                ".venv",
                "build",
                "dist",
            },
            check_unused=True,
        )
        errors, warnings = auditor.run()
        self.stats["audit_errors"] = errors
        self.stats["audit_warnings"] = warnings
        if errors > 0:
            print(
                f"\n⚠️  Found {errors} errors. Continue anyway? (y/n): ", end=""
            )
            try:
                response = input().strip().lower()
                return response in ("y", "yes")
            except Exception:
                return True
        return True

    def _transform(self, tree: ast.Module) -> Tuple[ast.Module, Dict[str, int]]:
        parallelizer = HyperAutoParallelizer()
        jit_on = self.inject_jit and NUMBA_AVAIL
        if jit_on:
            parallelizer.skip_functions = {
                id(node) for node in JITInjector().njit_candidates(tree)
            }
        tree = parallelizer.visit(tree)
        stats = {
            "parallelized_loops": parallelizer.loop_counter,
            "parallelized_tasks": parallelizer.task_counter,
            "jit_functions": 0,
            "vectorized_functions": 0,
        }
        if jit_on:
            jit_injector = JITInjector()
            tree = jit_injector.inject(tree)
            stats["jit_functions"] = jit_injector.jit_count
            stats["vectorized_functions"] = jit_injector.vectorize_count
        ast.fix_missing_locations(tree)
        return tree, stats

    def _optimize_ast(self, tree: ast.Module) -> ast.Module:
        tree, stats = self._transform(tree)
        self.stats.update(stats)
        return tree

    @staticmethod
    def _runtime_globals() -> Dict[str, Any]:
        """Names that optimized code refers to."""
        names = {
            "HyperBoost": HyperBoost,
            "Boost": HyperBoost,
            "GPU_ACCELERATOR": GPU_ACCELERATOR,
            "HYPER_CACHE": HYPER_CACHE,
            "HARDWARE": HARDWARE,
            "prange": prange,
        }
        if NUMBA_AVAIL:
            names["njit"] = njit
            names["_hyper_njit"] = safe_njit
            names["jit"] = jit
            names["vectorize"] = vectorize
        return names

    def _import_roots(self) -> List[Path]:
        """Folders whose modules are optimized when the program imports them."""
        if self.module_name is None:
            return [self.script_path.parent]
        top = self.module_name.split(".", maxsplit=1)[0]
        spec = sys.modules.get(top)
        spec = getattr(spec, "__spec__", None) or importlib.util.find_spec(top)
        locations = getattr(spec, "submodule_search_locations", None)
        return [Path(p) for p in locations or ()]

    def _prepare_import_optimizer(self) -> None:
        """Optimize the project's modules now, so the results can be shown."""
        if not (self.optimize and self.optimize_imports):
            return
        roots = self._import_roots()
        if not roots:
            return
        self.import_optimizer = ImportOptimizer(
            roots,
            self._transform,
            self._runtime_globals(),
            cache_key=f"jit={self.inject_jit and NUMBA_AVAIL}",
        )
        self.import_optimizer.prepare(skip=[self.script_path])

    def _start_import_optimizer(self) -> None:
        if self.import_optimizer is not None:
            self.import_optimizer.install()

    def _print_optimization_results(self, entry_optimized: bool) -> None:
        hook = self.import_optimizer
        rows = [
            ("Parallelized Loops", "parallelized_loops"),
            ("Parallelized Tasks", "parallelized_tasks"),
            ("JIT Functions", "jit_functions"),
            ("Vectorized Functions", "vectorized_functions"),
        ]
        entry = [
            str(self.stats[k]) if entry_optimized else "-" for _, k in rows
        ]
        project = (
            [str(hook.project_stats[k]) for _, k in rows] if hook else None
        )
        project_title = (
            f"Project ({hook.project_modules} modules)" if hook else ""
        )
        if RICH_AVAIL:
            table = Table(title="Optimization Results")
            table.add_column("Metric", style="cyan")
            table.add_column("Entry file", style="green")
            if project is not None:
                table.add_column(project_title, style="green")
            for i, (label, _) in enumerate(rows):
                cells = [label, entry[i]]
                if project is not None:
                    cells.append(project[i])
                table.add_row(*cells)
            console.print(table)
            return
        for i, (label, _) in enumerate(rows):
            line = f"   {label}: {entry[i]}"
            if project is not None:
                line += f" (project: {project[i]})"
            print(line)
        if hook is not None:
            print(f"   Project modules optimized: {hook.project_modules}")

    def _stop_import_optimizer(self) -> None:
        hook = self.import_optimizer
        if hook is None:
            return
        hook.uninstall()
        if hook.modules_optimized:
            s = hook.stats
            print(
                f"   Optimized modules used: {hook.modules_optimized} "
                f"({s['parallelized_loops']} loops, "
                f"{s['parallelized_tasks']} tasks, "
                f"{s['jit_functions']} JIT, "
                f"{s['vectorized_functions']} vectorized)"
            )

    def _prepare_globals(self) -> Dict[str, Any]:
        global_env = {
            "__name__": "__main__",
            "__file__": str(self.script_path),
            "__builtins__": builtins,
            "__package__": None,
            "__spec__": None,
            **self._runtime_globals(),
        }
        spec = self._module_spec
        if spec is not None:
            global_env["__package__"] = spec.parent
            global_env["__spec__"] = spec
            global_env["__loader__"] = spec.loader
            global_env["__file__"] = spec.origin
        return global_env

    def _resolve_module(self) -> None:
        """Find the module the way ``python -m`` does and use its file."""
        name = self.module_name
        sys.path.insert(0, os.getcwd())
        try:
            spec = importlib.util.find_spec(name)
            if spec is not None and spec.submodule_search_locations is not None:
                spec = importlib.util.find_spec(f"{name}.__main__")
                if spec is None:
                    print(
                        f"Error: '{name}' is a package and cannot be directly executed."
                    )
                    sys.exit(1)
        except (ImportError, ValueError) as e:
            print(f"Error: Cannot find module '{name}': {e}")
            sys.exit(1)
        if spec is None or spec.loader is None or not spec.origin:
            print(f"Error: No module named '{name}'.")
            sys.exit(1)
        self._module_spec = spec
        self.script_path = Path(spec.origin).resolve()
        if not self.script_path.is_file():
            try:
                self._module_code = spec.loader.get_code(spec.name)
            except Exception as e:
                print(f"Error: Cannot load module '{name}': {e}")
                sys.exit(1)
        sys.argv[0] = spec.origin

    def _check_script_file(self) -> None:
        if not self.script_path.exists():
            print(f"Error: File '{self.script_path}' not found.")
            sys.exit(1)
        if not self.script_path.is_file():
            print(f"Error: '{self.script_path}' is not a file.")
            sys.exit(1)
        try:
            with open(self.script_path, "rb"):
                pass
        except OSError as e:
            print(f"Error: Cannot read '{self.script_path}': {e.strerror or e}")
            sys.exit(1)

    def execute(self) -> None:
        if self.module_name is not None:
            self._resolve_module()
        if self._module_code is None:
            self._check_script_file()
        display_name = self.module_name or self.script_path.name
        if RICH_AVAIL:
            serializer = "cloudpickle" if CLOUDPICKLE_AVAIL else "pickle"
            console.print(
                Panel(
                    f"[bold green]⚡ TurboScan HYPER Execution[/bold green]\n[dim]Script: {display_name}[/dim]\n[dim]CPUs: {HARDWARE.cpu_count} | GPUs: {GPU_COUNT}[/dim]\n[dim]Serializer: {serializer}[/dim]",
                    border_style="green",
                )
            )
        else:
            serializer = (
                "cloudpickle ✓"
                if CLOUDPICKLE_AVAIL
                else "pickle (consider: pip install cloudpickle)"
            )
            print(f"⚡ TurboScan HYPER: Executing {display_name}")
            print(f"   CPUs: {HARDWARE.cpu_count} | GPUs: {GPU_COUNT}")
            print(f"   Serializer: {serializer}")
        if self.audit_first:
            print("\n[Phase 1/3] Running integrated audit...")
            if not self._run_audit():
                print("Execution aborted.")
                sys.exit(1)
        print("\n[Phase 2/3] Optimizing code...")
        compiled_code = self._module_code
        if compiled_code is None:
            compiled_code = self._load_non_source()
        entry_optimized = compiled_code is None and self.optimize
        if compiled_code is None:
            compiled_code = self._compile_source()
            entry_optimized = entry_optimized and self._entry_optimized
        self._prepare_import_optimizer()
        if self.optimize:
            self._print_optimization_results(entry_optimized)
        print("\n[Phase 3/3] Executing...")
        print("=" * 60)
        if self.module_name is None:
            sys.path.insert(0, str(self.script_path.parent))
        global_env = self._prepare_globals()
        self._start_import_optimizer()
        start_time = time.perf_counter()
        exit_code = 0
        try:
            exec(compiled_code, global_env)
        except KeyboardInterrupt:
            print("\n\nExecution interrupted.")
            exit_code = 130
        except SystemExit as e:
            exit_code = self._exit_code(e.code)
        except Exception:
            import traceback

            traceback.print_exc()
            exit_code = 1
        elapsed = time.perf_counter() - start_time
        print("=" * 60)
        print(f"\n✅ Execution completed in {elapsed:.3f}s")
        self._stop_import_optimizer()
        cache_stats = HYPER_CACHE.stats
        if cache_stats["hits"] + cache_stats["misses"] > 0:
            print(
                f"   Cache: {cache_stats['hit_rate']:.1%} hit rate ({cache_stats['hits']} hits, {cache_stats['misses']} misses)"
            )
        if exit_code:
            sys.exit(exit_code)

    def _compile_source(self) -> Any:
        source_code = self._read_source()
        try:
            tree = ast.parse(source_code)
            if self.optimize:
                tree = self._optimize_ast(tree)
            compiled_code = compile(
                tree, filename=str(self.script_path), mode="exec"
            )
            self._entry_optimized = self.optimize
        except SyntaxError as e:
            print(f"Syntax error at line {e.lineno}: {e.msg}")
            sys.exit(1)
        except Exception as e:
            self._entry_optimized = False
            print(f"⚠️  Optimization failed ({e}). Running unoptimized.")
            compiled_code = compile(
                source_code, filename=str(self.script_path), mode="exec"
            )
        return compiled_code

    def _read_source(self) -> str:
        """Decode the script like Python does: BOM, then coding cookie."""
        try:
            return importlib.util.decode_source(self.script_path.read_bytes())
        except (OSError, SyntaxError, LookupError, UnicodeDecodeError) as e:
            print(f"Error: Cannot decode '{self.script_path}': {e}")
            sys.exit(1)

    def _load_non_source(self) -> Any:
        """Return code for a .pyc file or zip application, else None."""
        path = self.script_path
        if zipfile.is_zipfile(path):
            print("   Zip application: running without optimization.")
            launcher = (
                "import runpy\n"
                f"runpy.run_path({str(path)!r}, run_name='__main__')\n"
            )
            return compile(launcher, filename=str(path), mode="exec")
        with open(path, "rb") as f:
            header = f.read(16)
            if header[:4] == importlib.util.MAGIC_NUMBER:
                print("   Compiled bytecode: running without optimization.")
                return marshal.loads(f.read())
        if path.suffix.lower() == ".pyc":
            print(f"Error: '{path}' was compiled for another Python version.")
            sys.exit(1)
        return None

    @staticmethod
    def _exit_code(code: Any) -> int:
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(code, file=sys.stderr)
        return 1
