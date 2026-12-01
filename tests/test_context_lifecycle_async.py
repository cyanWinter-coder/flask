"""Async-specific context generation regression tests.

Flask runs async views through ``asgiref``, which copies the active
``contextvars`` context onto a worker thread and lets asyncio tasks copy it
again. Paired push/pop switching must keep the binding correct across that
boundary, and each request must resolve its own context.
"""

from __future__ import annotations

import asyncio

import pytest

from flask import Flask
from flask import request
from flask.globals import _cv_app

pytest.importorskip("asgiref")


def test_async_nested_teardown_error_restores_context() -> None:
    app = Flask(__name__)

    @app.teardown_request
    def teardown(exc: BaseException | None) -> None:
        if request.path == "/inner":
            raise RuntimeError("async inner teardown failed")

    @app.route("/outer")
    async def outer() -> str:
        try:
            with app.test_request_context("/inner"):
                assert request.path == "/inner"
        except Exception:
            # The grouped teardown error is expected from the inner pop.
            pass

        return request.path

    client = app.test_client()

    response = client.get("/outer")
    assert response.status_code == 200
    assert response.data == b"/outer"
    assert _cv_app.get(None) is None

    # A second async request gets a fresh context and is not affected.
    response = client.get("/outer")
    assert response.status_code == 200
    assert response.data == b"/outer"
    assert _cv_app.get(None) is None


def test_async_teardown_error_does_not_leak_binding() -> None:
    app = Flask(__name__)

    @app.teardown_request
    async def teardown(exc: BaseException | None) -> None:
        await asyncio.sleep(0)
        if request.path == "/boom":
            raise RuntimeError("async teardown failed")

    @app.get("/ok")
    async def ok() -> str:
        await asyncio.sleep(0)
        return "ok"

    @app.get("/boom")
    async def boom() -> str:
        await asyncio.sleep(0)
        return "boom"

    client = app.test_client()

    with pytest.raises(ExceptionGroup, match="context teardown"):  # noqa: F821
        client.get("/boom")

    assert _cv_app.get(None) is None

    response = client.get("/ok")
    assert response.status_code == 200
    assert response.data == b"ok"
    assert _cv_app.get(None) is None


def test_async_tasks_share_request_within_request_but_not_across() -> None:
    app = Flask(__name__)
    seen: list[tuple[str, object, object]] = []

    @app.route("/<name>")
    async def who(name: str) -> str:
        view_ctx = _cv_app.get()

        async def child_task() -> object:
            await asyncio.sleep(0)
            return _cv_app.get()

        task_ctx = await asyncio.create_task(child_task())
        seen.append((name, view_ctx, task_ctx))
        return name

    client = app.test_client()

    assert client.get("/a").status_code == 200
    assert client.get("/b").status_code == 200

    assert len(seen) == 2
    # A task spawned by a request copies that request's context generation.
    assert seen[0][1] is seen[0][2]
    assert seen[1][1] is seen[1][2]
    # Different requests never share the same context object.
    assert seen[0][1] is not seen[1][1]

    assert _cv_app.get(None) is None


def test_async_view_nested_context_identity() -> None:
    app = Flask(__name__)
    nested_ids: list[int] = []

    @app.route("/")
    async def index() -> str:
        outer = _cv_app.get()

        async def use_nested() -> None:
            with app.test_request_context("/nested") as nested:
                nested_ids.append(id(nested))
                assert _cv_app.get() is nested
                await asyncio.sleep(0)
                assert request.path == "/nested"

        await use_nested()
        assert _cv_app.get() is outer
        assert request.path == "/"
        return ""

    response = app.test_client().get("/")
    assert response.status_code == 200
    assert len(nested_ids) == 1
    assert _cv_app.get(None) is None
