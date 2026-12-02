"""Optimize a project's own modules while the program imports them."""

import ast
import hashlib
import importlib.abc
import importlib.machinery
import marshal
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

CACHE_FORMAT = 2
PREPARE_LIMIT = 5000
SKIPPED_DIRS = frozenset(
    {
        "site-packages",
        "dist-packages",
        "venv",
        ".venv",
        "env",
        ".env",
        "node_modules",
        "build",
        "dist",
        ".git",
        "__pycache__",
    }
)
STATS_KEYS = (
    "parallelized_loops",
    "parallelized_tasks",
    "jit_functions",
    "vectorized_functions",
)

OptimizeFn = Callable[[ast.Module], Tuple[ast.Module, Dict[str, int]]]


def _transformer_fingerprint() -> str:
    """Hash the transformer sources so a changed TurboScan drops the cache."""
    package = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for name in ("ast_transform", "jit", "executor"):
        for path in sorted((package / name).glob("*.py")):
            digest.update(path.read_bytes())
    return digest.hexdigest()


class OptimizingLoader(importlib.machinery.SourceFileLoader):
    """Source loader that optimizes the module before running it."""

    def __init__(self, fullname: str, path: str, hook: "ImportOptimizer"):
        super().__init__(fullname, path)
        self._hook = hook

    def get_code(self, fullname: str) -> Any:
        return self._hook.compile_module(self.get_data(self.path), self.path)

    def exec_module(self, module: Any) -> None:
        for name, value in self._hook.runtime_globals.items():
            module.__dict__.setdefault(name, value)
        super().exec_module(module)


class ImportOptimizer(importlib.abc.MetaPathFinder):
    """
    Meta path finder for the modules under ``roots``.

    Optimized code never goes to ``__pycache__``, so worker processes
    and later plain runs keep loading the original bytecode.
    """

    def __init__(
        self,
        roots: Iterable[Path],
        optimize: OptimizeFn,
        runtime_globals: Dict[str, Any],
        cache_key: str = "",
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.roots: List[Path] = [Path(r).resolve() for r in roots]
        self._optimize = optimize
        self.runtime_globals = runtime_globals
        self._own_package = Path(__file__).resolve().parent.parent
        self._cache_key = f"{CACHE_FORMAT}:{sys.version}:{cache_key}:" + (
            _transformer_fingerprint()
        )
        self._cache_dir = cache_dir or (
            Path(tempfile.gettempdir()) / ".turboscan_code"
        )
        self.modules_optimized = 0
        self.stats: Dict[str, int] = dict.fromkeys(STATS_KEYS, 0)
        self.project_modules = 0
        self.project_stats: Dict[str, int] = dict.fromkeys(STATS_KEYS, 0)

    def install(self) -> None:
        if self not in sys.meta_path:
            sys.meta_path.insert(0, self)

    def uninstall(self) -> None:
        while self in sys.meta_path:
            sys.meta_path.remove(self)

    def covers(self, path: Path) -> bool:
        try:
            path = path.resolve()
        except OSError:
            return False
        if self._own_package in path.parents:
            return False
        for root in self.roots:
            if path == root or root in path.parents:
                inner = path.relative_to(root).parts[:-1]
                return not SKIPPED_DIRS.intersection(inner)
        return False

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if (
            spec is None
            or type(spec.loader) is not importlib.machinery.SourceFileLoader
            or not spec.origin
            or not self.covers(Path(spec.origin))
        ):
            return None
        spec.loader = OptimizingLoader(fullname, spec.origin, self)
        return spec

    def prepare(self, skip: Iterable[Path] = ()) -> None:
        """
        Optimize every project module ahead of time and count the changes.

        Results land in the cache, so the imports that follow are fast.
        """
        skipped = {Path(p).resolve() for p in skip}
        for path in self._project_files():
            if path in skipped:
                continue
            try:
                _, stats = self._code_and_stats(path.read_bytes(), str(path))
            except (OSError, SyntaxError, ValueError):
                continue
            if any(stats.values()):
                self.project_modules += 1
                for key in STATS_KEYS:
                    self.project_stats[key] += stats.get(key, 0)

    def _project_files(self) -> List[Path]:
        files: List[Path] = []
        for root in self.roots:
            for folder, dirs, names in os.walk(root):
                dirs[:] = sorted(
                    d
                    for d in dirs
                    if d not in SKIPPED_DIRS and not d.startswith(".")
                )
                for name in sorted(names):
                    if name.endswith(".py"):
                        files.append(Path(folder, name).resolve())
                        if len(files) >= PREPARE_LIMIT:
                            return files
        return files

    def compile_module(self, source: bytes, path: str) -> Any:
        code, stats = self._code_and_stats(source, str(Path(path).resolve()))
        if any(stats.values()):
            self.modules_optimized += 1
            for key in STATS_KEYS:
                self.stats[key] += stats.get(key, 0)
        return code

    def _code_and_stats(
        self, source: bytes, path: str
    ) -> Tuple[Any, Dict[str, int]]:
        digest = hashlib.sha256(
            self._cache_key.encode() + b"\0" + path.encode() + b"\0" + source
        ).hexdigest()
        cache_file = self._cache_dir / f"{digest}.bin"
        cached = self._read_cache(cache_file)
        if cached is not None:
            return cached
        code, stats = self._build(source, path)
        self._write_cache(cache_file, code, stats)
        return code, stats

    def _build(self, source: bytes, path: str) -> Tuple[Any, Dict[str, int]]:
        tree = ast.parse(source, filename=path)
        try:
            tree, stats = self._optimize(tree)
            return compile(tree, path, "exec", dont_inherit=True), stats
        except Exception:
            plain = compile(source, path, "exec", dont_inherit=True)
            return plain, dict.fromkeys(STATS_KEYS, 0)

    @staticmethod
    def _read_cache(cache_file: Path) -> Optional[Tuple[Any, Dict[str, int]]]:
        try:
            code, stats = marshal.loads(cache_file.read_bytes())
        except Exception:
            return None
        return code, stats

    def _write_cache(self, cache_file: Path, code: Any, stats: Dict) -> None:
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(marshal.dumps((code, stats)))
            tmp.replace(cache_file)
        except (OSError, ValueError):
            pass
