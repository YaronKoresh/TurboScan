import argparse
import importlib.util
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from turboscan import (
    GPU_AVAIL,
    HARDWARE,
    NUMBA_AVAIL,
    NUMPY_AVAIL,
    RAY_AVAIL,
    RICH_AVAIL,
    HyperAuditor,
    HyperBoost,
    HyperExecutor,
    console,
)

if RICH_AVAIL:
    from rich.table import Table

SUBCOMMANDS = frozenset({"run", "audit", "info"})

HELP_EXAMPLES = """
Examples:
  {prog} script.py a b              Run script.py with arguments a and b
  {prog} mypkg a b                  Run package or module mypkg, like python -m
  {prog} --audit mypkg              Audit the project first, then run it
  {prog} run script.py              Audit the project, then run script.py
  {prog} run --fast script.py       Run script.py without the audit
  {prog} run -m mypkg a b           Audit, then run module mypkg like python -m
  {prog} audit .                    Audit the current directory
  {prog} audit /path/to/project     Audit a specific project

The short form ({prog} TARGET) runs a script, a folder with __main__.py
or an importable package or module, without the audit. Options must come
before the target. Everything after the target is passed to it unchanged.
"""


def _prog_name() -> str:
    """'turboscan' for the installed command, else 'python -m turboscan'."""
    launcher = (
        Path(sys.argv[0]).stem.lower() if sys.argv and sys.argv[0] else ""
    )
    return "turboscan" if launcher == "turboscan" else "python -m turboscan"


def _looks_like_module(name: str) -> bool:
    return not name.endswith((".py", ".pyw", ".pyc", ".pyz")) and all(
        part.isidentifier() for part in name.split(".")
    )


def _resolve_target(name: str) -> Tuple[str, bool]:
    """
    Return (target, as_module) for a script, folder or module name.

    An importable name runs like ``python -m``, so packages keep their
    relative imports; other folders run their ``__main__.py``.
    """
    if _looks_like_module(name) and not Path(name).is_file():
        sys.path.insert(0, os.getcwd())
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        finally:
            sys.path.pop(0)
        if spec is not None:
            return name, True
    path = Path(name)
    if path.is_dir() and (path / "__main__.py").is_file():
        return str(path / "__main__.py"), False
    return name, False


def _expand_short_form(argv: List[str]) -> Tuple[List[str], bool]:
    """Treat ``turboscan TARGET ...`` as ``turboscan run TARGET ...``."""
    if not argv or argv[0] in SUBCOMMANDS or argv[0] in ("-h", "--help"):
        return argv, False
    return ["run", *argv], True


def main(argv: Optional[List[str]] = None) -> None:
    prog = _prog_name()
    argv, short_form = _expand_short_form(
        list(sys.argv[1:] if argv is None else argv)
    )
    parser = argparse.ArgumentParser(
        prog=prog,
        usage=(
            f"{prog} [options] (script | folder | package) [args ...]\n"
            f"       {prog} {{run,audit,info}} ..."
        ),
        description="TurboScan - Maximum Performance Python Execution",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=HELP_EXAMPLES.format(prog=prog),
    )
    subparsers = parser.add_subparsers(dest="command")
    run_parser = subparsers.add_parser(
        "run",
        help="Run a Python script with HYPER optimization",
        usage="%(prog)s [options] (script | -m module) [args ...]",
    )
    run_parser.add_argument("script", nargs="?", help="Script to execute")
    run_parser.add_argument(
        "script_args", nargs=argparse.REMAINDER, help="Script arguments"
    )
    run_parser.add_argument(
        "--fast", action="store_true", help="Skip audit for faster startup"
    )
    run_parser.add_argument(
        "--audit",
        action="store_true",
        help="Audit the project before running (the run command always does)",
    )
    run_parser.add_argument(
        "--no-optimize", action="store_true", help="Disable AST optimization"
    )
    run_parser.add_argument(
        "--no-jit", action="store_true", help="Disable JIT injection"
    )
    run_parser.add_argument(
        "--entry-only",
        action="store_true",
        help="Optimize only the entry file, not the project modules it imports",
    )
    run_parser.add_argument(
        "--debug", action="store_true", help="Enable Debug Mode"
    )
    run_parser.add_argument(
        "-m",
        dest="module",
        nargs=argparse.REMAINDER,
        metavar="module",
        help="Run a library module as a script, like python -m",
    )
    audit_parser = subparsers.add_parser(
        "audit", help="Audit a project directory"
    )
    audit_parser.add_argument(
        "root", nargs="?", default=".", help="Project root directory"
    )
    audit_parser.add_argument(
        "--exclude",
        nargs="+",
        default=[
            ".git",
            "node_modules",
            "venv",
            "__pycache__",
            "tests",
            "docs",
            "env",
            ".venv",
            "build",
            "dist",
        ],
        help="Directories to exclude",
    )
    audit_parser.add_argument(
        "--no-unused", action="store_true", help="Skip unused import check"
    )
    subparsers.add_parser("info", help="Show system information")
    args = parser.parse_args(argv)
    if args.command == "info" or (args.command is None and not argv):
        if RICH_AVAIL:
            table = Table(title="TurboScan - System Info")
            table.add_column("Component", style="cyan")
            table.add_column("Status", style="green")
            table.add_row(
                "CPU Cores",
                f"{HARDWARE.cpu_count} ({HARDWARE.cpu_count_physical} physical)",
            )
            table.add_row(
                "Memory", f"{HARDWARE.memory_total / 1024**3:.1f} GB total"
            )
            table.add_row("GPU Available", "Yes" if GPU_AVAIL else "No")
            if GPU_AVAIL:
                for i, name in enumerate(HARDWARE.gpu_names):
                    table.add_row(
                        f"  GPU {i}",
                        f"{name} ({HARDWARE.gpu_memory[i] / 1024**3:.1f} GB)",
                    )
            table.add_row("Ray", "Available" if RAY_AVAIL else "Not installed")
            table.add_row(
                "Numba JIT", "Available" if NUMBA_AVAIL else "Not installed"
            )
            table.add_row(
                "NumPy", "Available" if NUMPY_AVAIL else "Not installed"
            )
            console.print(table)
        else:
            print("TurboScan - System Info")
            print(
                f"  CPUs: {HARDWARE.cpu_count} ({HARDWARE.cpu_count_physical} physical)"
            )
            print(f"  Memory: {HARDWARE.memory_total / 1024**3:.1f} GB")
            print(f"  GPU: {('Yes' if GPU_AVAIL else 'No')}")
            print(f"  Ray: {('Yes' if RAY_AVAIL else 'No')}")
            print(f"  Numba: {('Yes' if NUMBA_AVAIL else 'No')}")
        return
    elif args.command == "audit":
        root_path = Path(args.root).resolve()
        if not root_path.is_dir():
            parser.error(f"audit root '{args.root}' is not a directory")
        auditor = HyperAuditor(
            root_path, set(args.exclude), check_unused=not args.no_unused
        )
        errors, _warnings = auditor.run()
        sys.exit(1 if errors > 0 else 0)
    elif args.command == "run":
        if args.debug:
            HyperBoost.set_debug(True)
        audit_first = args.audit if short_form else not args.fast
        options = {
            "audit_first": audit_first,
            "optimize": not args.no_optimize,
            "inject_jit": not args.no_jit,
        }
        if args.entry_only:
            options["optimize_imports"] = False
        if args.module is not None:
            if not args.module:
                run_parser.error("argument -m: expected a module name")
            module, *module_args = args.module
            sys.argv = [module, *module_args]
            executor = HyperExecutor(module, as_module=True, **options)
        elif args.script is None:
            run_parser.error("a script or -m module is required")
        else:
            target, as_module = _resolve_target(args.script)
            sys.argv = [target, *args.script_args]
            if as_module:
                executor = HyperExecutor(target, as_module=True, **options)
            else:
                executor = HyperExecutor(target, **options)
        executor.execute()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
