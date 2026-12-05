from collections.abc import Iterator
from typing import Annotated, BinaryIO
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.exc import OperationalError
from starlette.background import BackgroundTask

from proteinlab.backend.artifacts import ArtifactUnavailable
from proteinlab.backend.models import Artifact, EntrySource
from proteinlab.backend.runs import Runs, missing
from proteinlab.backend.schemas import (
    AlgorithmView,
    ApiProblem,
    EntryCreate,
    EntryPatch,
    EntryView,
    Envelope,
    ErrorDetail,
    RunView,
    SubmissionView,
    SubmitRun,
)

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


def install_api(app: FastAPI) -> None:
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


@router.get("/entries", operation_id="listEntries")
def list_entries(
    runs: Service, source: EntrySource = EntrySource.USER, limit: Limit = 50, offset: Offset = 0
) -> Envelope[list[EntryView]]:
    return ok(runs.entries(source, limit, offset))


@router.put("/entries/{entry_id}", operation_id="createEntry")
def create_entry(entry_id: UUID, payload: EntryCreate, runs: Service) -> Envelope[EntryView]:
    return ok(runs.create_entry(entry_id, payload))


@router.get("/entries/{entry_id}", operation_id="getEntry")
def get_entry(entry_id: UUID, runs: Service) -> Envelope[EntryView]:
    return ok(runs.entry(entry_id))


@router.patch("/entries/{entry_id}", operation_id="updateEntry")
def update_entry(entry_id: UUID, payload: EntryPatch, runs: Service) -> Envelope[EntryView]:
    return ok(runs.update_entry(entry_id, payload))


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
