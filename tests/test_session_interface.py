import logging
import os

import pytest
from itsdangerous import URLSafeTimedSerializer

import flask
from flask.globals import app_ctx
from flask.sessions import SessionInterface


def test_open_session_with_endpoint():
    """If request.endpoint (or other URL matching behavior) is needed
    while loading the session, RequestContext.match_request() can be
    called manually.
    """

    class MySessionInterface(SessionInterface):
        def save_session(self, app, session, response):
            pass

        def open_session(self, app, request):
            app_ctx.match_request()
            assert request.endpoint is not None

    app = flask.Flask(__name__)
    app.session_interface = MySessionInterface()

    @app.get("/")
    def index():
        return "Hello, World!"

    response = app.test_client().get("/")
    assert response.status_code == 200


def test_bad_signature_starts_empty_session(app, client, caplog):
    """A tampered cookie is never trusted. The request gets an empty session
    and a warning is logged explaining what happened.
    """

    @app.get("/")
    def index():
        return dict(flask.session)

    client.set_cookie("session", "tampered.value")

    with caplog.at_level(logging.WARNING, logger="flask.sessions"):
        response = client.get("/")

    assert response.json == {}
    assert "invalid signature" in caplog.text
    # The empty, unmodified session must not produce a new cookie.
    assert not response.headers.getlist("Set-Cookie")


def test_expired_signature_starts_empty_session(app, client, caplog, monkeypatch):
    """A correctly signed but expired cookie is discarded in favor of an
    empty session, with an explanatory log record.
    """
    import itsdangerous.timed as timed

    serializer = URLSafeTimedSerializer(app.secret_key, salt=app.session_interface.salt)
    real_time = timed.time.time
    monkeypatch.setattr(timed.time, "time", lambda: real_time() - 99999)
    expired = serializer.dumps({"existing": "data"})

    @app.get("/")
    def index():
        return dict(flask.session)

    client.set_cookie("session", expired)

    with caplog.at_level(logging.INFO, logger="flask.sessions"):
        response = client.get("/")

    assert response.json == {}
    assert "expired" in caplog.text or "invalid timestamp" in caplog.text
    assert not response.headers.getlist("Set-Cookie")


def test_oversize_session_is_not_saved(app, client, caplog):
    """When the signed cookie does not fit ``MAX_COOKIE_SIZE``, no
    Set-Cookie header is written so the previously committed cookie remains
    the baseline instead of being replaced by one browsers will drop.
    """
    app.config["MAX_COOKIE_SIZE"] = 4093

    @app.post("/")
    def index():
        # Random tokens do not compress, reliably exceeding the limit.
        flask.session["data"] = {f"key{i}": os.urandom(12).hex() for i in range(300)}
        return "ok"

    with caplog.at_level(logging.WARNING, logger="flask.sessions"):
        with pytest.warns(UserWarning, match="cookie is too large"):
            response = client.post("/")

    assert response.status_code == 200
    assert not response.headers.getlist("Set-Cookie")
    # Flask adds its own log signal in addition to Werkzeug's warning.
    assert "size limit" in caplog.text
    # The Vary header reflects that the session was accessed.
    assert "cookie" in response.headers["Vary"].lower()


def test_oversize_session_keeps_previous_baseline(app, client):
    """After an oversize write is refused, the next request still sees the
    last successfully committed session rather than a half-written state.
    """

    @app.post("/small")
    def small():
        flask.session["k"] = "v"
        return "ok"

    @app.post("/big")
    def big():
        flask.session["data"] = {f"key{i}": os.urandom(12).hex() for i in range(300)}
        return "ok"

    @app.get("/")
    def index():
        return dict(flask.session)

    assert client.post("/small").headers.getlist("Set-Cookie")
    with pytest.warns(UserWarning, match="cookie is too large"):
        assert not client.post("/big").headers.getlist("Set-Cookie")
    assert client.get("/").json == {"k": "v"}


def test_zero_cookie_size_limit_disables_guard(app, client, recwarn):
    """A ``MAX_COOKIE_SIZE`` of 0 disables the limit, matching Werkzeug's
    ``dump_cookie``; large sessions are still written without a warning.
    """
    app.config["MAX_COOKIE_SIZE"] = 0

    @app.post("/")
    def index():
        flask.session["data"] = {f"key{i}": os.urandom(12).hex() for i in range(300)}
        return "ok"

    response = client.post("/")
    assert response.headers.getlist("Set-Cookie")
    assert not recwarn


def test_serialization_failure_does_not_modify_response(app, client, caplog):
    """If signing the session raises, the error is contained and logged
    instead of letting the request fail or leaving a partial response.
    """

    class NotSerializable:
        pass

    @app.post("/")
    def index():
        flask.session["value"] = NotSerializable()
        return "ok"

    with caplog.at_level(logging.ERROR, logger="flask.sessions"):
        response = client.post("/")

    assert response.status_code == 200
    assert not response.headers.getlist("Set-Cookie")
    assert "not saved" in caplog.text


def test_normal_session_and_flash_still_work(app, client):
    """The common paths must be unchanged: normal writes round-trip and
    flashing a message still persists through the session cookie.
    """

    @app.post("/set")
    def set_value():
        flask.session["k"] = "v"
        flask.flash("hello")
        return "ok"

    @app.get("/")
    def index():
        return {
            "session": dict(flask.session),
            "flashes": flask.get_flashed_messages(),
        }

    response = client.post("/set")
    assert response.headers.getlist("Set-Cookie")
    assert client.get("/").json == {
        "session": {"k": "v", "_flashes": [["message", "hello"]]},
        "flashes": ["hello"],
    }


def test_cleared_session_still_deletes_cookie(app, client):
    """Emptying a modified session still instructs the browser to drop the
    existing cookie; the size guard only applies to new writes.
    """

    @app.post("/set")
    def set_value():
        flask.session["k"] = "v"
        return "ok"

    @app.post("/clear")
    def clear():
        flask.session.clear()
        return "ok"

    assert client.post("/set").headers.getlist("Set-Cookie")
    response = client.post("/clear")
    assert any(
        header.startswith("session=;")
        for header in response.headers.getlist("Set-Cookie")
    )
