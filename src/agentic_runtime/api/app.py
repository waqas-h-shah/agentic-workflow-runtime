"""FastAPI control plane for starting runs and resolving approval gates."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from agentic_runtime.api.schemas import (
    CreateRunRequest,
    DecisionRequest,
    RunResponse,
    RunSummaryResponse,
    build_run_response,
)
from agentic_runtime.errors import AgenticRuntimeError, InvalidTransitionError, RunNotFoundError
from agentic_runtime.runtime import WorkflowRuntime
from agentic_runtime.version import __version__


def create_app(runtime: WorkflowRuntime) -> FastAPI:
    """Build the control plane around an already constructed runtime."""

    app = FastAPI(
        title="Agentic Workflow Runtime",
        version=__version__,
        summary="Planner, executor, and critic workflows with human approval gates.",
    )
    app.state.runtime = runtime

    @app.exception_handler(RunNotFoundError)
    async def _missing(_request: Request, exc: RunNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(InvalidTransitionError)
    async def _conflict(_request: Request, exc: InvalidTransitionError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(AgenticRuntimeError)
    async def _bad_request(_request: Request, exc: AgenticRuntimeError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/tools")
    def list_tools() -> dict[str, list[dict]]:
        return {"tools": runtime.registry.descriptors()}

    @app.get("/runs", response_model=list[RunSummaryResponse])
    def list_runs() -> list[RunSummaryResponse]:
        return [
            RunSummaryResponse(
                run_id=item.id,
                goal=item.goal,
                status=item.status,
                error=item.error,
                created_at=item.created_at,
                updated_at=item.updated_at,
            )
            for item in runtime.list_runs()
        ]

    @app.post("/runs", response_model=RunResponse, status_code=201)
    async def create_run(body: CreateRunRequest) -> RunResponse:
        if body.plan is not None:
            state = await runtime.start_plan(
                body.plan,
                budget=body.budget,
                metadata=body.metadata,
                goal=body.goal,
            )
        else:
            state = await runtime.start_goal(body.goal, budget=body.budget, metadata=body.metadata)
        return build_run_response(state)

    @app.get("/runs/{run_id}", response_model=RunResponse)
    def get_run(run_id: str) -> RunResponse:
        return build_run_response(runtime.get(run_id))

    @app.post("/runs/{run_id}/approve", response_model=RunResponse)
    async def approve(run_id: str, body: DecisionRequest) -> RunResponse:
        state = await runtime.resume(
            run_id,
            decision="approve",
            step_id=body.step_id,
            comment=body.comment,
        )
        return build_run_response(state)

    @app.post("/runs/{run_id}/reject", response_model=RunResponse)
    async def reject(run_id: str, body: DecisionRequest) -> RunResponse:
        state = await runtime.resume(
            run_id,
            decision="reject",
            step_id=body.step_id,
            comment=body.comment,
        )
        return build_run_response(state)

    return app
