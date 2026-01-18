#!/usr/bin/env python3

"""Evaluation script for running classification experiments.

This script loads an evaluator from a Python module and runs the evaluation.
The module should define an evaluator instance in the ``__evaluator__`` variable.

Examples:
    Basic usage::

        python scripts/eval.py experiments/rf_experiment.py

    With options::

        python scripts/eval.py experiments/my_exp.py --verbose
        python scripts/eval.py experiments/my_exp.py --dry-run
        python scripts/eval.py experiments/*.py --parallel

    Multiple experiments::

        python scripts/eval.py exp1.py exp2.py exp3.py
        python scripts/eval.py experiments/*.py --parallel

Module format:
    The experiment module should define ``__evaluator__``::

        # experiments/rf_experiment.py
        from sklearn.ensemble import RandomForestClassifier
        from common.eval import StandardEvaluator

        __evaluator__ = StandardEvaluator(
            dataset="data/dataset.joblib",
            estimator=RandomForestClassifier(n_estimators=100),
            n_rounds=5,
            n_folds=5,
        )
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import sys
import typing as t

# Add the root directory to sys.path so we can import from common/
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.cli import console  # noqa: E402
from common.eval import BaseEvaluator  # noqa: E402
from common.eval import EvaluationResult  # noqa: E402
from common.eval import run  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Args:
    """Parsed command-line arguments."""

    modules: t.List[pathlib.Path]
    """Paths to evaluator module files."""

    varname: str
    """Variable name containing the evaluator instance."""

    verbose: bool
    """Enable verbose output."""

    parallel: bool
    """Run multiple evaluators in parallel."""

    dry_run: bool
    """Validate modules without running evaluation."""

    @classmethod
    def from_namespace(cls, ns: argparse.Namespace) -> Args:
        """Create Args from argparse namespace."""
        return cls(
            modules=[pathlib.Path(p) for p in ns.modules],
            varname=ns.varname,
            verbose=ns.verbose,
            parallel=ns.parallel,
            dry_run=ns.dry_run,
        )


def load_evaluator(
    module_path: pathlib.Path,
    varname: str,
    verbose: bool = False,
) -> t.Optional[BaseEvaluator]:
    """Load an evaluator from a module file.

    Args:
        module_path: Path to the Python module.
        varname: Variable name containing the evaluator.
        verbose: Whether to enable verbose mode on the evaluator.

    Returns:
        Loaded evaluator instance, or None if loading failed.
    """
    try:
        evaluator = BaseEvaluator.load(module_path, varname=varname)
        if verbose:
            evaluator.verbose = True
        return evaluator
    except FileNotFoundError:
        console.error(f"Module not found: {module_path}")
        return None
    except ImportError as e:
        console.error(f"Failed to import module {module_path}: {e}")
        return None
    except ValueError as e:
        console.error(f"Invalid module {module_path}: {e}")
        return None
    except TypeError as e:
        console.error(f"Type error in {module_path}: {e}")
        return None


def validate_evaluator(evaluator: BaseEvaluator, module_path: pathlib.Path) -> bool:
    """Validate an evaluator and print its configuration.

    Args:
        evaluator: The evaluator instance to validate.
        module_path: Path to the module (for display).

    Returns:
        True if valid, False otherwise.
    """
    console.header(f"Validating:  {module_path.name}")

    console.info(f"  Algorithm: {evaluator.algorithm_name}")
    console.info(f"  Primary Metric: {evaluator.primary_metric}")
    console.info(f"  Experiment Name: {evaluator.experiment_name}")
    console.info(f"  Rounds: {evaluator.n_rounds}")
    console.info(f"  Folds: {evaluator.n_folds}")
    console.info(f"  Stratified: {evaluator.stratified}")
    console.info(f"  Random State: {evaluator.random_state}")
    console.info(f"  Output Dir: {evaluator.output_dir}")
    console.info(f"  Save Models: {evaluator.save_models}")
    console.info(f"  Save Predictions: {evaluator.save_predictions}")
    console.info(f"  Save Visualizations: {evaluator.save_visualizations}")

    # Print subclass-specific config
    config_dict = evaluator.config_dict
    if config_dict:
        console.info("  Custom Config:")
        for key, value in config_dict.items():
            console.info(f"    {key}: {value}")

    console.success("  ✓ Valid")
    return True


def run_single(evaluator: BaseEvaluator, module_path: pathlib.Path) -> t.Optional[EvaluationResult]:
    """Run a single evaluator.

    Args:
        evaluator: The evaluator to run.
        module_path: Path to the module (for display).

    Returns:
        EvaluationResult if successful, None if failed.
    """
    try:
        return evaluator.run()
    except Exception as e:
        console.error(f"Evaluation failed for {module_path.name}: {e}")
        if evaluator.verbose:
            import traceback

            console.error(traceback.format_exc())
        return None


def run_evaluations(args: Args) -> int:
    """Run evaluations based on command-line arguments.

    Args:
        args:  Parsed command-line arguments.

    Returns:
        Exit code (0 for success, non-zero for failure).
    """
    console.banner("Classification Evaluation", subtitle="eval.py")

    # Load all evaluators
    console.header("Loading Evaluators")
    evaluators: t.List[t.Tuple[pathlib.Path, BaseEvaluator]] = []

    for module_path in args.modules:
        console.info(f"Loading: {module_path}")
        evaluator = load_evaluator(module_path, args.varname, args.verbose)
        if evaluator is None:
            return 1
        evaluators.append((module_path, evaluator))
        console.success(f"  ✓ Loaded {evaluator.algorithm_name}")

    console.info(f"Loaded {len(evaluators)} evaluator(s)")
    console.separator()

    # Validate all evaluators
    console.header("Validation")
    for module_path, evaluator in evaluators:
        if not validate_evaluator(evaluator, module_path):
            return 1
    console.separator()

    # Dry run check
    if args.dry_run:
        console.success("Dry run complete - all evaluators are valid")
        return 0

    # Run evaluations
    console.header("Running Evaluations")

    if len(evaluators) == 1:
        # Single evaluator
        module_path, evaluator = evaluators[0]
        result = run_single(evaluator, module_path)
        if result is None:
            return 1
        console.separator()
        console.success(f"Experiment complete: {result['exp_id']}")
        console.info(f"Results saved to: {result['exp_dir']}")
        console.info(f"Best {evaluator.primary_metric}:  {result['best_metrics'][evaluator.primary_metric]:.4f}")
        return 0
    # Multiple evaluators
    if args.parallel:
        console.info(f"Running {len(evaluators)} experiments in parallel...")
        try:
            results = run([ev for _, ev in evaluators], parallel=True)
        except Exception as e:
            console.error(f"Parallel execution failed: {e}")
            return 1
    else:
        results = []
        for i, (module_path, evaluator) in enumerate(evaluators):
            console.step(f"Experiment {i + 1}/{len(evaluators)}: {evaluator.experiment_name}")
            result = run_single(evaluator, module_path)
            if result is None:
                console.warning(f"Skipping failed experiment:  {module_path.name}")
                continue
            results.append(result)

    # Summary
    console.separator()
    console.header("Summary")
    successful = len(results) if isinstance(results, list) else 1
    failed = len(evaluators) - successful
    console.info(f"  Completed: {successful}/{len(evaluators)}")
    if failed > 0:
        console.warning(f"  Failed: {failed}")

    if isinstance(results, list):
        for i, result in enumerate(results):
            console.info(f"  [{i + 1}] {result['exp_id']}: {result['exp_dir']}")

    if failed > 0:
        return 1
    console.success("All experiments complete")
    return 0


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="eval.py",
        description="Run classification experiments from evaluator modules.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/eval.py experiments/rf_experiment.py
  python scripts/eval.py experiments/my_exp.py --verbose
  python scripts/eval.py experiments/my_exp.py --dry-run
  python scripts/eval.py exp1.py exp2.py --parallel
  python scripts/eval.py experiments/*.py --parallel

Module Format:
  The experiment module should define __evaluator__:

    from sklearn.ensemble import RandomForestClassifier
    from common.eval import StandardEvaluator

    __evaluator__ = StandardEvaluator(
        dataset="data/dataset.joblib",
        estimator=RandomForestClassifier(n_estimators=100),
        n_rounds=5,
        n_folds=5,
    )
        """,
    )

    parser.add_argument(
        "modules",
        type=str,
        nargs="+",
        metavar="MODULE",
        help="Path(s) to evaluator module file(s)",
    )

    parser.add_argument(
        "--varname",
        type=str,
        default="__evaluator__",
        metavar="NAME",
        help="Variable name containing the evaluator (default: __evaluator__)",
    )

    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose output and logging",
    )

    parser.add_argument(
        "-P",
        "--parallel",
        action="store_true",
        help="Run multiple experiments in parallel (requires multiprocessing)",
    )

    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Validate modules and print config without running",
    )

    return parser.parse_args()


def main() -> t.NoReturn:
    """Main entry point."""
    try:
        ns = parse_args()
        args = Args.from_namespace(ns)
        exit_code = run_evaluations(args)
        sys.exit(exit_code)
    except KeyboardInterrupt:
        console.warning("\nInterrupted by user")
        sys.exit(130)
    except Exception as e:
        console.error(f"Unexpected error: {e}")
        import traceback

        console.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
