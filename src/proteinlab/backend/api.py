from collections.abc import Iterator
from typing import Annotated, BinaryIO
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.exc import OperationalError
from starlette.background import BackgroundTask
from starlette.types import ASGIApp, Receive, Scope, Send

from proteinlab.backend.artifacts import ArtifactUnavailable
from proteinlab.backend.models import Artifact, EntrySource
from proteinlab.backend.reference_views import download_reference, get_reference, request_reference
from proteinlab.backend.run_analysis import run_analysis
from proteinlab.backend.runs import Runs, missing
from proteinlab.backend.schemas import (
    AlgorithmView,
    ApiProblem,
    ChemistryCatalogueView,
    EntryCreate,
    EntryPatch,
    EntryView,
    Envelope,
    ErrorDetail,
    GeometryReportView,
    PreviewRequest,
    PreviewResidueView,
    PreviewView,
    RamachandranView,
    ResidueChemistryView,
    RunAnalysisView,
    RunReferenceView,
    RunView,
    StructureStage,
    SubmissionView,
    SubmitRun,
)
from proteinlab.engine import chemistry, ramachandran
from proteinlab.engine.contracts import normalize_sequence
from proteinlab.engine.geometry import build_backbone, optional_degrees
from proteinlab.engine.structure import export_pdb, validate_geometry

router = APIRouter(
    prefix="/v1",
    responses={
        404: {"model": Envelope[None], "description": "Resource not found"},
        409: {"model": Envelope[None], "description": "Request conflicts with stored state"},
        422: {"model": Envelope[None], "description": "Invalid request"},
        503: {"model": Envelope[None], "description": "Database unavailable"},
    },
)


def get_runs(request: Request) -> Runs:
    return request.app.state.runs


Service = Annotated[Runs, Depends(get_runs)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]
MAX_PREVIEW_RESIDUES = 256
MAX_PREVIEW_BODY_BYTES = 64 * 1024


def ok[T](value: T) -> Envelope[T]:
    return Envelope(success=True, message="OK", data=value, error=None)


def error_response(problem: ApiProblem, details: list[str] | None = None) -> JSONResponse:
    body = Envelope[None](
        success=False,
        message=problem.message,
        data=None,
        error=ErrorDetail(code=problem.code, details=details or []),
    )
    return JSONResponse(status_code=problem.status, content=body.model_dump(mode="json"))


class PreviewBodyLimit:
    """Bound the preview request before the framework buffers and parses it."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/v1/previews":
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > MAX_PREVIEW_BODY_BYTES:
                response = error_response(
                    ApiProblem(413, "preview_body_limit", "Preview request is too large")
                )
                await response(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        forwarded = False

        async def bounded_receive():
            nonlocal forwarded
            if forwarded:
                return await receive()
            forwarded = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, bounded_receive, send)


def install_api(app: FastAPI) -> None:
    app.add_middleware(PreviewBodyLimit)

    @app.exception_handler(ApiProblem)
    async def handle_problem(_request: Request, error: ApiProblem):
        return error_response(error)

    @app.exception_handler(RequestValidationError)
    async def handle_validation(_request: Request, error: RequestValidationError):
        details = [
            f"{'.'.join(str(part) for part in item['loc'])} {item['msg']}"
            for item in error.errors()
        ]
        return error_response(ApiProblem(422, "invalid_request", "Invalid request"), details)

    @app.exception_handler(OperationalError)
    async def handle_database(_request: Request, _error: OperationalError):
        return error_response(ApiProblem(503, "database_unavailable", "Database unavailable"))

    app.include_router(router)


@router.get("/algorithms", operation_id="listAlgorithms")
def list_algorithms(runs: Service) -> Envelope[list[AlgorithmView]]:
    return ok(runs.algorithms())


@router.get("/chemistry/residues", operation_id="listResidueChemistry")
def list_residue_chemistry() -> Envelope[ChemistryCatalogueView]:
    return ok(
        ChemistryCatalogueView(
            chemistry_version=chemistry.dataset_version("chemistry"),
            hydropathy_scale=chemistry.HYDROPATHY_SCALE,
            protonation_policy=chemistry.PROTONATION_POLICY,
            unavailable_properties=list(chemistry.UNAVAILABLE_PROPERTIES),
            residues=[ResidueChemistryView.model_validate(item) for item in chemistry.residues()],
        )
    )


@router.post(
    "/previews",
    operation_id="createPreview",
    responses={413: {"model": Envelope[None], "description": "Preview request body too large"}},
)
def create_preview(request: PreviewRequest) -> Envelope[PreviewView]:
    try:
        sequence = normalize_sequence(request.sequence)
    except ValueError as error:
        raise ApiProblem(422, "invalid_sequence", str(error)) from None
    if len(sequence) > MAX_PREVIEW_RESIDUES:
        raise ApiProblem(
            422, "preview_limit", f"Preview supports at most {MAX_PREVIEW_RESIDUES} residues"
        )
    model = build_backbone(sequence)
    contours = ramachandran.observe(model)
    sites = [
        PreviewResidueView(
            index=site.index,
            number=site.number,
            chain_id=site.chain_id,
            code=site.code,
            component_id=site.component_id,
            phi_deg=optional_degrees(phi),
            psi_deg=optional_degrees(psi),
            omega_deg=optional_degrees(omega),
            ramachandran=RamachandranView.model_validate(contour) if contour is not None else None,
        )
        for site, phi, psi, omega, contour in zip(
            model.residues,
            model.torsions.phi,
            model.torsions.psi,
            model.torsions.omega,
            contours,
            strict=True,
        )
    ]
    return ok(
        PreviewView(
            sequence=model.sequence,
            kind="initial",
            representation="backbone",
            format="pdb",
            pdb=export_pdb(model),
            residues=sites,
            chemistry_version=model.chemistry_version,
            geometry_version=model.geometry_version,
            ramachandran_version=ramachandran.reference_version(),
            validation=GeometryReportView.model_validate(validate_geometry(model)),
        )
    )


@router.get("/entries", operation_id="listEntries")
def list_entries(
    runs: Service,
    source: EntrySource = EntrySource.USER,
    limit: Limit = 50,
    offset: Offset = 0,
    search: Annotated[str | None, Query(max_length=200)] = None,
) -> Envelope[list[EntryView]]:
    return ok(runs.entries(source, limit, offset, search))


@router.put("/entries/{entry_id}", operation_id="createEntry")
def create_entry(entry_id: UUID, payload: EntryCreate, runs: Service) -> Envelope[EntryView]:
    return ok(runs.create_entry(entry_id, payload))


@router.get("/entries/{entry_id}", operation_id="getEntry")
def get_entry(entry_id: UUID, runs: Service) -> Envelope[EntryView]:
    return ok(runs.entry(entry_id))


@router.patch("/entries/{entry_id}", operation_id="updateEntry")
def update_entry(entry_id: UUID, payload: EntryPatch, runs: Service) -> Envelope[EntryView]:
    return ok(runs.update_entry(entry_id, payload))


@router.delete("/entries/{entry_id}", operation_id="deleteEntry")
def delete_entry(entry_id: UUID, runs: Service) -> Envelope[None]:
    runs.delete_entry(entry_id)
    return ok(None)


@router.get("/entries/{entry_id}/runs", operation_id="listEntryRuns")
def list_entry_runs(
    entry_id: UUID, runs: Service, limit: Limit = 50, offset: Offset = 0
) -> Envelope[list[RunView]]:
    return ok(runs.history(entry_id, limit, offset))


@router.post(
    "/runs",
    status_code=202,
    responses={200: {"model": Envelope[SubmissionView], "description": "Reused completed run"}},
    operation_id="submitRun",
)
def submit_run(payload: SubmitRun, runs: Service, response: Response) -> Envelope[SubmissionView]:
    result = runs.submit(payload)
    if result.disposition == "reused":
        response.status_code = 200
    return ok(result)


@router.get("/runs/{run_id}", operation_id="getRun")
def get_run(run_id: UUID, runs: Service) -> Envelope[RunView]:
    return ok(runs.get(run_id))


@router.get(
    "/runs/{run_id}/analysis",
    responses={410: {"model": Envelope[None], "description": "Saved structure unavailable"}},
    operation_id="getRunAnalysis",
)
def get_run_analysis(
    run_id: UUID, runs: Service, stage: StructureStage = "backbone"
) -> Envelope[RunAnalysisView]:
    return ok(run_analysis(runs, run_id, stage))


@router.get("/runs/{run_id}/reference", operation_id="getRunReference")
def get_run_reference(
    run_id: UUID, runs: Service, request: Request, stage: StructureStage = "backbone"
) -> Envelope[RunReferenceView]:
    return ok(get_reference(runs, run_id, stage, request.app.state.usalign_executable))


@router.post("/runs/{run_id}/reference", operation_id="requestRunReference")
def request_run_reference(
    run_id: UUID,
    runs: Service,
    request: Request,
    stage: StructureStage = "backbone",
    retry: bool = False,
) -> Envelope[RunReferenceView]:
    request_reference(runs, run_id, retry)
    return ok(get_reference(runs, run_id, stage, request.app.state.usalign_executable))


@router.get(
    "/runs/{run_id}/reference/artifacts/{artifact_id}",
    response_class=Response,
    responses={
        200: {
            "content": {
                "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
            }
        },
        410: {"model": Envelope[None], "description": "Source artifact is missing or corrupted"},
    },
    operation_id="downloadReferenceArtifact",
)
def download_reference_artifact(run_id: UUID, artifact_id: UUID, runs: Service) -> Response:
    content, filename, media_type = download_reference(runs, run_id, artifact_id)
    return Response(
        content,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename, safe='')}"},
    )


@router.post("/runs/{run_id}/cancellation", operation_id="cancelRun")
def cancel_run(run_id: UUID, runs: Service) -> Envelope[RunView]:
    return ok(runs.cancel(run_id))


def artifact_chunks(handle: BinaryIO) -> Iterator[bytes]:
    while chunk := handle.read(1024 * 1024):
        yield chunk


@router.get(
    "/runs/{run_id}/artifacts/{artifact_id}",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {
                "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
            }
        },
        410: {"model": Envelope[None], "description": "Artifact is missing or corrupted"},
    },
    operation_id="downloadArtifact",
)
def download_artifact(run_id: UUID, artifact_id: UUID, runs: Service) -> StreamingResponse:
    with runs.sessions() as session:
        artifact = session.get(Artifact, artifact_id)
        if artifact is None or artifact.run_id != run_id:
            raise missing("artifact")
        try:
            handle = runs.artifacts.open_verified(artifact)
        except ArtifactUnavailable:
            raise ApiProblem(410, "artifact_unavailable", "The artifact is unavailable") from None
        filename = f"{artifact.id}.{artifact.format}"
        return StreamingResponse(
            artifact_chunks(handle),
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(artifact.size_bytes),
            },
            background=BackgroundTask(handle.close),
        )
