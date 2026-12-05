"""Scientific execution contracts independent of the application stack."""

from proteinlab.engine.contracts import ExecutionContext, RunSnapshot, SolverResult
from proteinlab.engine.registry import InstalledSolver, SolverRegistry, run_solver

__all__ = [
    "ExecutionContext",
    "InstalledSolver",
    "RunSnapshot",
    "SolverRegistry",
    "SolverResult",
    "run_solver",
]
