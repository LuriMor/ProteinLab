"""Resolve or prepare distribution-only guidance within a solver's wall budget."""

import logging
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from time import monotonic

from proteinlab.engine.casp.alignment_cache import retained_alignment
from proteinlab.engine.casp.pair_geometry_cache import (
    geometry_index,
    guided_inputs,
    register_pair_geometry,
)
from proteinlab.engine.contracts import ExecutionContext
from proteinlab.engine.scientific_storage import SCIENTIFIC_MOUNT, require_scientific_storage

log = logging.getLogger(__name__)
MODEL_ROOT = SCIENTIFIC_MOUNT / ".local/casp-models/trrosetta-v1"


def prepare_guidance(
    sequence: str, context: ExecutionContext, *, use_fragment_fusion: bool = False
):
    guide, status, inputs = guided_inputs(
        sequence, context, use_fragment_fusion=use_fragment_fusion
    )
    if use_fragment_fusion or status["status"] != "unavailable":
        return guide, status, inputs

    def unavailable(reason: str, *, state: str = "unavailable"):
        return None, {"status": state, "reason": reason, "cache_reason": status["reason"]}, {}

    model = Path(os.environ.get("PROTEINLAB_CASP_TRROSETTA_MODEL", str(MODEL_ROOT / "savedmodel")))
    if not model.is_dir():
        return unavailable(f"{status['reason']}. Local trRosetta is unconfigured")
    limit = context.remaining_seconds()
    if limit is not None and limit < 12:
        return unavailable("Insufficient wall budget to prepare learned guidance", state="skipped")
    alignment, intake = retained_alignment(sequence, context)
    if alignment is None:
        return unavailable(f"No eligible exact-sequence alignment ({intake['status']})")

    index = geometry_index()
    default_packages = MODEL_ROOT / "packages"
    packages_value = os.environ.get("PROTEINLAB_CASP_TRROSETTA_PACKAGES")
    packages = (
        Path(packages_value)
        if packages_value
        else (default_packages if default_packages.is_dir() else None)
    )
    scratch = None
    published = False
    try:
        resources = (model, index) if packages is None else (model, index, packages)
        if any(not path.is_absolute() for path in resources):
            raise ValueError("Local trRosetta resources require absolute paths")
        require_scientific_storage(*resources)
        cache = index.parent / "inferred"
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        scratch = Path(mkdtemp(dir=cache, prefix=sha256(sequence.encode()).hexdigest()[:12] + "-"))
        msa = scratch / "retained.a3m"
        msa.write_bytes(alignment)
        output = scratch / "prediction"
        env = os.environ.copy()
        # A source checkout or installed application can both resolve this module in the child.
        python_paths = [str(Path(__file__).resolve().parents[3])]
        if packages is not None:
            python_paths.insert(0, str(packages))
        env["PYTHONPATH"] = os.pathsep.join(python_paths)
        limit = context.remaining_seconds()
        deadline = monotonic() + (30 if limit is None else min(30, limit / 3))
        with (
            (scratch / "inference.log").open("wb") as stream,
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "proteinlab.engine.casp.pair_inference",
                    "--msa",
                    str(msa),
                    "--model",
                    str(model),
                    "--output",
                    str(output),
                ],
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            ) as process,
        ):
            try:
                while process.poll() is None:
                    context.checkpoint()
                    left = deadline - monotonic()
                    if left <= 0:
                        return unavailable("Local trRosetta inference timed out", state="failed")
                    try:
                        process.wait(timeout=min(0.25, left))
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    process.kill()
            if process.returncode:
                log.warning("Local trRosetta exited with status %d", process.returncode)
                return unavailable("Local trRosetta inference failed", state="failed")
        context.checkpoint()
        register_pair_geometry(
            sequence,
            output / "distributions.npz",
            output / "prediction.json",
            index,
            alignment=msa,
        )
        published = True
    except (OSError, ValueError, KeyError, TypeError):
        log.exception("Could not prepare local trRosetta distributions")
        return unavailable(
            "Local trRosetta resources or output failed verification", state="failed"
        )
    finally:
        if scratch is not None and not published:
            rmtree(scratch)

    guide, learned, inputs = guided_inputs(sequence, context)
    return guide, {**learned, "inference": "local-trrosetta"}, inputs
