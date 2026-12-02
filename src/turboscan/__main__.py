import argparse
import sys
from pathlib import Path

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

HELP_EXAMPLES = """
Examples:
  python -m turboscan run script.py          Run with full optimization
  python -m turboscan run --fast script.py   Skip audit for faster startup
  python -m turboscan run script.py a b      Pass a and b to the script
  python -m turboscan run -m mypkg a b       Run module mypkg like python -m
  python -m turboscan audit .                Audit current directory
  python -m turboscan audit /path/to/project Audit specific project

Options of run must come before the script or -m. Everything after the
script, or after the module name, is passed to it unchanged.
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m turboscan",
        description="TurboScan - Maximum Performance Python Execution",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=HELP_EXAMPLES,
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
    args = parser.parse_args()
    if args.command == "info" or (args.command is None and len(sys.argv) == 1):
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
        options = {
            "audit_first": not args.fast,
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
            sys.argv = [args.script, *args.script_args]
            executor = HyperExecutor(args.script, **options)
        executor.execute()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
