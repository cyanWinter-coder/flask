"""Regression tests for paired context generation switching.

A context push binds the current ``ContextVar`` generation and the matching
pop must restore the previous layer. This has to hold even when teardown
functions raise, when entering a context fails after the variable was bound,
and when the test client preserves contexts across requests.
"""

from __future__ import annotations

import pytest

import flask
from flask import Blueprint
from flask import Flask
from flask import request
from flask.globals import _cv_app
from flask.sessions import SessionInterface
from flask.testing import FlaskClient


def test_nested_teardown_error_restores_outer_context(app: Flask) -> None:
    @app.teardown_request
    def teardown(exc: BaseException | None) -> None:
        if request.path == "/inner":
            raise RuntimeError("inner teardown failed")

    with app.test_request_context("/outer") as outer:
        assert _cv_app.get() is outer
        assert request.path == "/outer"

        with pytest.raises(ExceptionGroup, match="context teardown"):  # noqa: F821
            with app.test_request_context("/inner"):
                assert request.path == "/inner"

        # The failed inner pop restored the outer layer.
        assert _cv_app.get() is outer
        assert flask.has_request_context()
        assert request.path == "/outer"

    assert _cv_app.get(None) is None
    assert not flask.has_app_context()


def test_teardown_error_on_request_does_not_leak_context(
    app: Flask, client: FlaskClient
) -> None:
    @app.teardown_request
    def teardown(exc: BaseException | None) -> None:
        if request.path == "/boom":
            raise RuntimeError("request teardown failed")

    @app.get("/ok")
    def ok() -> str:
        return "ok"

    @app.get("/boom")
    def boom() -> str:
        return "boom"

    with pytest.raises(ExceptionGroup, match="context teardown"):  # noqa: F821
        client.get("/boom")

    assert _cv_app.get(None) is None
    assert not flask.has_request_context()

    # The client and context machinery remain usable.
    response = client.get("/ok")
    assert response.status_code == 200
    assert response.data == b"ok"
    assert _cv_app.get(None) is None


def test_blueprint_teardown_error_resets_to_previous_layer(app: Flask) -> None:
    blueprint = Blueprint("bp", __name__)

    @blueprint.teardown_request
    def blueprint_teardown(exc: BaseException | None) -> None:
        raise RuntimeError("blueprint teardown failed")

    @blueprint.get("/")
    def bp_index() -> str:
        return "bp"

    @app.get("/other")
    def other() -> str:
        return "other"

    app.register_blueprint(blueprint, url_prefix="/bp")

    client = app.test_client()

    with pytest.raises(ExceptionGroup, match="context teardown") as exc_info:  # noqa: F821
        client.get("/bp/")

    # The blueprint teardown error is grouped as the request teardown failure.
    request_group = exc_info.value.exceptions[0]
    assert isinstance(request_group, ExceptionGroup)  # noqa: F821
    assert "request teardown" in request_group.message
    assert isinstance(request_group.exceptions[0], RuntimeError)

    assert _cv_app.get(None) is None

    response = client.get("/other")
    assert response.status_code == 200
    assert response.data == b"other"
    assert _cv_app.get(None) is None


def test_blueprint_view_stacks_nested_context_after_teardown_error(
    app: Flask,
) -> None:
    @app.teardown_request
    def teardown(exc: BaseException | None) -> None:
        if request.path == "/inner":
            raise RuntimeError("nested teardown failed")

    blueprint = Blueprint("bp", __name__)

    @blueprint.get("/")
    def bp_index() -> str:
        # Stack another request context on top of the blueprint request.
        with pytest.raises(ExceptionGroup, match="context teardown"):  # noqa: F821
            with app.test_request_context("/inner"):
                pass

        # The blueprint request layer is still the active context.
        assert request.path == "/bp/"
        return "bp"

    app.register_blueprint(blueprint, url_prefix="/bp")

    response = app.test_client().get("/bp/")
    assert response.status_code == 200
    assert response.data == b"bp"
    assert _cv_app.get(None) is None


def test_push_signal_error_rolls_back_partial_context(app: Flask) -> None:
    def fail(sender: Flask, **kwargs: object) -> None:
        raise RuntimeError("appcontext_pushed receiver failed")

    with flask.appcontext_pushed.connected_to(fail, app):
        with pytest.raises(RuntimeError, match="appcontext_pushed receiver failed"):
            with app.app_context():
                pass

    assert _cv_app.get(None) is None
    assert not flask.has_app_context()


def test_failed_push_restores_previous_layer(app: Flask) -> None:
    def fail(sender: Flask, **kwargs: object) -> None:
        raise RuntimeError("appcontext_pushed receiver failed")

    with app.app_context() as outer:
        assert _cv_app.get() is outer

        with flask.appcontext_pushed.connected_to(fail, app):
            with pytest.raises(RuntimeError, match="appcontext_pushed receiver failed"):
                with app.app_context():
                    pass

        # The partially entered inner context was rolled back to the outer.
        assert _cv_app.get() is outer
        assert flask.current_app._get_current_object() is app

    assert _cv_app.get(None) is None


class _FailingSessionInterface(SessionInterface):
    def open_session(self, app: Flask, request: object) -> object:
        raise RuntimeError("session open failed")

    def save_session(self, app: Flask, session: object, response: object) -> None:
        pass


def test_push_session_error_rolls_back_partial_request_context() -> None:
    app = Flask(__name__)
    app.session_interface = _FailingSessionInterface()

    with pytest.raises(RuntimeError, match="session open failed"):
        with app.test_request_context("/failure"):
            pass

    assert _cv_app.get(None) is None
    assert not flask.has_request_context()
    assert not flask.has_app_context()


def test_session_error_during_dispatched_request_still_cleans_up() -> None:
    # The WSGI path pushes and pops explicitly in try/finally, so a session
    # failure during push is handled by the request's pop rather than the
    # context-manager rollback; the error response is still produced.
    app = Flask(__name__)
    app.session_interface = _FailingSessionInterface()

    @app.route("/")
    def index() -> str:
        return "should not be reached"

    response = app.test_client().get("/")
    assert response.status_code == 500
    assert _cv_app.get(None) is None
    assert not flask.has_request_context()


def test_preserved_client_after_teardown_error_does_not_corrupt_stack(
    app: Flask,
) -> None:
    @app.teardown_request
    def teardown(exc: BaseException | None) -> None:
        if request.path == "/boom":
            raise RuntimeError("preserved request teardown failed")

    @app.get("/ok")
    def ok() -> str:
        return "ok"

    @app.get("/boom")
    def boom() -> str:
        return "boom"

    client = app.test_client()

    with client:
        with pytest.raises(ExceptionGroup, match="context teardown"):  # noqa: F821
            client.get("/boom")

        # The failed context is not kept for re-pushing.
        assert client._new_contexts == []

        response = client.get("/ok")
        assert response.status_code == 200
        assert response.data == b"ok"
        assert _cv_app.get().request.path == "/ok"

    # Leaving the client block closes the preserved successful context only;
    # the stale failed context must not be re-popped and raise here.
    assert _cv_app.get(None) is None

    response = client.get("/ok")
    assert response.status_code == 200
    assert response.data == b"ok"
    assert _cv_app.get(None) is None


def test_manual_push_pop_pairs_remain_supported(app: Flask) -> None:
    ctx = app.test_request_context("/manual")
    ctx.push()
    try:
        assert request.path == "/manual"
        assert _cv_app.get() is ctx
    finally:
        ctx.pop()

    assert _cv_app.get(None) is None

    # A second paired use of the same context object still works.
    with ctx:
        assert request.path == "/manual"

    assert _cv_app.get(None) is None
