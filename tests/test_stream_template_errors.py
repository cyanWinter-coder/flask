import logging

import pytest
from jinja2 import TemplateNotFound

import flask


def _connect_rendered(app, recorded):
    def record(sender, template, context):
        recorded.append((template, context))

    flask.template_rendered.connect(record, app)
    return record


def _disconnect_rendered(app, record):
    flask.template_rendered.disconnect(record, app)


def test_stream_template_success_renders_and_sends_signal(app, client):
    recorded = []
    record = _connect_rendered(app, recorded)

    @app.route("/")
    def index():
        return flask.stream_template_string(
            "{{ value }}-{% for i in range(2) %}{{ i }}{% endfor %}",
            value=7,
        )

    try:
        rv = client.get("/")
        assert rv.status_code == 200
        assert rv.data == b"7-01"
        assert len(recorded) == 1
        template, context = recorded[0]
        assert template.name is None
        assert context["value"] == 7
    finally:
        _disconnect_rendered(app, record)


def test_stream_template_applies_context_processors(app, client):
    @app.context_processor
    def context_processor():
        return {"injected_value": "from-processor"}

    @app.route("/")
    def index():
        return flask.stream_template_string(
            "{{ value }}|{{ injected_value }}", value=23
        )

    rv = client.get("/")
    assert rv.data == b"23|from-processor"


def test_stream_before_render_signal_can_mutate_context(app, client):
    recorded = []

    def record(sender, template, context):
        context["whiskey"] = 43
        recorded.append(template)

    flask.before_render_template.connect(record, app)

    @app.route("/")
    def index():
        return flask.stream_template_string("{{ whiskey }}")

    try:
        rv = client.get("/")
        assert rv.data == b"43"
        assert len(recorded) == 1
    finally:
        flask.before_render_template.disconnect(record, app)


def test_stream_template_mid_failure_is_contained_with_one_diagnostic(
    app, client, caplog
):
    rendered = []
    record = _connect_rendered(app, rendered)

    @app.route("/")
    def index():
        return flask.stream_template_string(
            "partial-page-{% include 'missing_included.html' %}-tail"
        )

    try:
        with caplog.at_level(logging.ERROR):
            rv = client.get("/")

        # Headers and the first chunk were already committed, so the status
        # stays 200 and only the prefix produced before the failure reaches
        # the client. The stream ends instead of raising through the server.
        assert rv.status_code == 200
        assert rv.data == b"partial-page-"

        # The success signal must not record a failed render.
        assert rendered == []

        diagnostics = [
            r
            for r in caplog.records
            if r.getMessage().startswith("Error while streaming template")
        ]
        assert len(diagnostics) == 1
        message = diagnostics[0].getMessage()
        assert "<string>" in message
        assert "TemplateNotFound" in message
        # The formatted record (including the traceback) locates the missing
        # template and the failing template.
        assert "missing_included.html" in caplog.text
        assert "Traceback" in caplog.text
    finally:
        _disconnect_rendered(app, record)


def test_stream_template_mid_runtime_failure_logs_location(app, client, caplog):
    @app.template_filter("uid999_boom")
    def boom(value):
        raise RuntimeError("filter blew up")

    @app.route("/")
    def index():
        return flask.stream_template_string(
            "begin-{{ 'ok' }}-{{ 'x' | uid999_boom }}-end"
        )

    with caplog.at_level(logging.ERROR):
        rv = client.get("/")

    assert rv.status_code == 200
    assert rv.data == b"begin-ok-"

    diagnostics = [
        r
        for r in caplog.records
        if r.getMessage().startswith("Error while streaming template")
    ]
    assert len(diagnostics) == 1
    assert "RuntimeError" in diagnostics[0].getMessage()
    assert "filter blew up" in caplog.text


def test_stream_template_first_chunk_failure_rolls_back_under_testing(app, client):
    # The failure occurs while producing the first chunk, inside the view, so
    # Flask's normal dispatch error handling owns it. With TESTING enabled
    # the exception propagates to the test client.
    @app.route("/")
    def index():
        return flask.stream_template_string(
            "{% include 'missing_first_chunk.html' %}after"
        )

    with pytest.raises(TemplateNotFound, match="missing_first_chunk.html"):
        client.get("/")


def test_stream_template_first_chunk_failure_returns_500_in_production(caplog):
    app = flask.Flask(__name__)
    app.config.update(TESTING=False, DEBUG=False)

    @app.route("/")
    def index():
        return flask.stream_template_string("{% include 'missing_first_prod.html' %}")

    with caplog.at_level(logging.ERROR):
        rv = app.test_client().get("/")

    assert rv.status_code == 500
    assert b"Internal Server Error" in rv.data
    # The standard Flask exception diagnostic is emitted once by the normal
    # error handling path and locates the missing template.
    assert "Exception on / [GET]" in caplog.text
    assert "missing_first_prod.html" in caplog.text


def test_stream_template_failure_never_writes_debug_details_to_body(
    app, client, caplog
):
    secret = "TOP_SECRET_LOCAL_VALUE_9f3a2b"

    @app.template_filter("uid999_secret_boom")
    def secret_boom(value):
        raise RuntimeError("render failed")

    @app.route("/")
    def index():
        view_local = secret
        return flask.stream_template_string(
            "before-{{ 'x' | uid999_secret_boom }}-after",
            secret_context=view_local,
        )

    with caplog.at_level(logging.ERROR):
        rv = client.get("/")

    assert rv.status_code == 200
    assert rv.data == b"before-"
    # No traceback, frame locals, or context values are appended to the
    # production response, and the secret does not even appear in the
    # formatted diagnostic.
    assert secret.encode() not in rv.data
    assert secret not in caplog.text
    assert b"secret_context" not in rv.data
    assert b"Traceback" not in rv.data
    assert b"RuntimeError" not in rv.data


def test_stream_template_empty_template_streams_empty_body_and_signals(app, client):
    recorded = []
    record = _connect_rendered(app, recorded)

    @app.route("/")
    def index():
        return flask.stream_template_string("")

    try:
        rv = client.get("/")
        assert rv.status_code == 200
        assert rv.data == b""
        assert len(recorded) == 1
    finally:
        _disconnect_rendered(app, record)


def test_stream_template_file_failure_diagnostic_names_template(tmp_path, caplog):
    app = flask.Flask(__name__, template_folder=str(tmp_path))
    (tmp_path / "stream_broken.html").write_text(
        "line-one\n{% include 'stream_missing_include.html' %}\nline-three\n",
        encoding="utf8",
    )

    @app.route("/")
    def index():
        return flask.stream_template("stream_broken.html")

    with caplog.at_level(logging.ERROR):
        rv = app.test_client().get("/")

    assert rv.status_code == 200
    assert rv.data.startswith(b"line-one\n")
    assert b"line-three" not in rv.data

    diagnostics = [
        r
        for r in caplog.records
        if r.getMessage().startswith("Error while streaming template")
    ]
    assert len(diagnostics) == 1
    assert "stream_broken.html" in diagnostics[0].getMessage()
    assert "stream_missing_include.html" in caplog.text


def test_stream_output_matches_full_render(app, client):
    source = "{% for i in range(3) %}<li>{{ i }}:{{ name }}</li>{% endfor %}"

    @app.route("/stream")
    def stream():
        return flask.stream_template_string(source, name="n")

    @app.route("/full")
    def full():
        return flask.render_template_string(source, name="n")

    c = app.test_client()
    expected = b"<li>0:n</li><li>1:n</li><li>2:n</li>"
    assert c.get("/stream").data == expected
    assert c.get("/full").data == expected


def test_stream_generator_contains_failure_when_iterated_directly(app, caplog):
    with app.app_context():
        gen = flask.stream_template_string(
            "ok-prefix-{% include 'missing_direct.html' %}"
        )
        with caplog.at_level(logging.ERROR):
            chunks = list(gen)

    assert chunks == ["ok-prefix-"]
    assert any(
        r.getMessage().startswith("Error while streaming template")
        and "missing_direct.html" in caplog.text
        for r in caplog.records
    )


def test_stream_template_client_disconnect_closes_without_diagnostic(caplog, app):
    # Consume only the first chunks then close the WSGI iterator, simulating
    # a client disconnect. Closing the stream must not be reported as a
    # render failure.
    import io

    @app.route("/")
    def index():
        return flask.stream_template_string(
            "A{% for i in range(100) %}<li>{{ i }}</li>{% endfor %}Z"
        )

    environ = {
        "REQUEST_METHOD": "GET",
        "PATH_INFO": "/",
        "SERVER_NAME": "localhost",
        "SERVER_PORT": "80",
        "wsgi.url_scheme": "http",
        "wsgi.input": io.BytesIO(b""),
        "wsgi.errors": io.StringIO(),
    }
    iterator = app.wsgi_app(environ, lambda status, headers: None)

    with caplog.at_level(logging.ERROR):
        # Pull a few chunks, then close the iterator as a disconnected
        # WSGI server would.
        for _ in range(3):
            next(iterator)
        iterator.close()

    assert not [
        r
        for r in caplog.records
        if r.getMessage().startswith("Error while streaming template")
    ]
