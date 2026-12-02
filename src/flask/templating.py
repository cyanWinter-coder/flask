from __future__ import annotations

import typing as t

from jinja2 import BaseLoader
from jinja2 import Environment as BaseEnvironment
from jinja2 import Template
from jinja2 import TemplateNotFound

from .ctx import AppContext
from .globals import app_ctx
from .helpers import stream_with_context
from .signals import before_render_template
from .signals import template_rendered

if t.TYPE_CHECKING:  # pragma: no cover
    from .sansio.app import App
    from .sansio.scaffold import Scaffold


def _default_template_ctx_processor() -> dict[str, t.Any]:
    """Default template context processor.  Replaces the ``request`` and ``g``
    proxies with their concrete objects for faster access.
    """
    ctx = app_ctx._get_current_object()
    rv: dict[str, t.Any] = {"g": ctx.g}

    if ctx.has_request:
        rv["request"] = ctx.request
        # The session proxy cannot be replaced, accessing it gets
        # RequestContext.session, which sets session.accessed.

    return rv


class Environment(BaseEnvironment):
    """Works like a regular Jinja environment but has some additional
    knowledge of how Flask's blueprint works so that it can prepend the
    name of the blueprint to referenced templates if necessary.
    """

    def __init__(self, app: App, **options: t.Any) -> None:
        if "loader" not in options:
            options["loader"] = app.create_global_jinja_loader()
        BaseEnvironment.__init__(self, **options)
        self.app = app


class DispatchingJinjaLoader(BaseLoader):
    """A loader that looks for templates in the application and all
    the blueprint folders.
    """

    def __init__(self, app: App) -> None:
        self.app = app

    def get_source(
        self, environment: BaseEnvironment, template: str
    ) -> tuple[str, str | None, t.Callable[[], bool] | None]:
        if self.app.config["EXPLAIN_TEMPLATE_LOADING"]:
            return self._get_source_explained(environment, template)
        return self._get_source_fast(environment, template)

    def _get_source_explained(
        self, environment: BaseEnvironment, template: str
    ) -> tuple[str, str | None, t.Callable[[], bool] | None]:
        attempts = []
        rv: tuple[str, str | None, t.Callable[[], bool] | None] | None
        trv: None | (tuple[str, str | None, t.Callable[[], bool] | None]) = None

        for srcobj, loader in self._iter_loaders(template):
            try:
                rv = loader.get_source(environment, template)
                if trv is None:
                    trv = rv
            except TemplateNotFound:
                rv = None
            attempts.append((loader, srcobj, rv))

        from .debughelpers import explain_template_loading_attempts

        explain_template_loading_attempts(self.app, template, attempts)

        if trv is not None:
            return trv
        raise TemplateNotFound(template)

    def _get_source_fast(
        self, environment: BaseEnvironment, template: str
    ) -> tuple[str, str | None, t.Callable[[], bool] | None]:
        for _srcobj, loader in self._iter_loaders(template):
            try:
                return loader.get_source(environment, template)
            except TemplateNotFound:
                continue
        raise TemplateNotFound(template)

    def _iter_loaders(self, template: str) -> t.Iterator[tuple[Scaffold, BaseLoader]]:
        loader = self.app.jinja_loader
        if loader is not None:
            yield self.app, loader

        for blueprint in self.app.iter_blueprints():
            loader = blueprint.jinja_loader
            if loader is not None:
                yield blueprint, loader

    def list_templates(self) -> list[str]:
        result = set()
        loader = self.app.jinja_loader
        if loader is not None:
            result.update(loader.list_templates())

        for blueprint in self.app.iter_blueprints():
            loader = blueprint.jinja_loader
            if loader is not None:
                for template in loader.list_templates():
                    result.add(template)

        return list(result)


def _render(ctx: AppContext, template: Template, context: dict[str, t.Any]) -> str:
    app = ctx.app
    app.update_template_context(ctx, context)
    before_render_template.send(
        app, _async_wrapper=app.ensure_sync, template=template, context=context
    )
    rv = template.render(context)
    template_rendered.send(
        app, _async_wrapper=app.ensure_sync, template=template, context=context
    )
    return rv


def render_template(
    template_name_or_list: str | Template | list[str | Template],
    **context: t.Any,
) -> str:
    """Render a template by name with the given context.

    :param template_name_or_list: The name of the template to render. If
        a list is given, the first name to exist will be rendered.
    :param context: The variables to make available in the template.
    """
    ctx = app_ctx._get_current_object()
    template = ctx.app.jinja_env.get_or_select_template(template_name_or_list)
    return _render(ctx, template, context)


def render_template_string(source: str, **context: t.Any) -> str:
    """Render a template from the given source string with the given
    context.

    :param source: The source code of the template to render.
    :param context: The variables to make available in the template.
    """
    ctx = app_ctx._get_current_object()
    template = ctx.app.jinja_env.from_string(source)
    return _render(ctx, template, context)


def _report_stream_error(app: App, template: Template, exc: Exception) -> None:
    """Log the single diagnostic for a template failure that happens after
    the streamed response has committed its first chunk.

    The response status and headers can no longer change at that point, and
    the partial page has already reached the client. The diagnostic is kept
    in the server log only: it names the template and the location when
    available, with the traceback for the full context. Traceback frame
    locals are never written into the response, so debug information cannot
    leak local variables onto a production page.
    """
    name = template.name or "<string>"
    lineno = getattr(exc, "lineno", None)

    if lineno:
        target = f"{name} at line {lineno}"
    else:
        target = name

    app.logger.exception(
        "Error while streaming template %s: %s: %s",
        target,
        type(exc).__name__,
        exc,
    )


def _stream(
    ctx: AppContext, template: Template, context: dict[str, t.Any]
) -> t.Iterator[str]:
    app = ctx.app
    app.update_template_context(ctx, context)
    before_render_template.send(
        app, _async_wrapper=app.ensure_sync, template=template, context=context
    )

    # Template loading (locating and compiling the template) already happened
    # when the ``Template`` object was obtained. Advance the render iterator
    # once here, while the view is still on the dispatch/error-handling
    # boundary, and buffer the first chunk. This makes template loading and
    # first-chunk output a rollback-able stage: if producing the first chunk
    # fails (for example a missing ``{% include %}`` at the top of the
    # template), the exception propagates out of the view and Flask's normal
    # error handling returns a proper error response instead of a 200 with a
    # truncated page. The buffered chunk is replayed as the first output.
    # ``Template.generate`` is a generator function, so the iterator also
    # supports ``close``; its declared return type is only ``Iterator``.
    render = t.cast(t.Generator[str, None, None], template.generate(context))
    # ``None`` means the template produced no chunks (an empty template),
    # which is a successful render with an empty body.
    first_chunk: str | None = next(render, None)

    def generate() -> t.Iterator[str]:
        try:
            if first_chunk is not None:
                yield first_chunk

            yield from render
        except Exception as exc:
            # The first chunk and response headers are already committed, so
            # the error cannot be turned into an error response. Emit exactly
            # one locatable diagnostic and end the stream cleanly rather than
            # letting the exception propagate through the WSGI server. The
            # ``template_rendered`` success signal is not sent.
            _report_stream_error(app, template, exc)
            return
        else:
            # The whole template was produced successfully. Keep the signal
            # timing and arguments identical to the non-rollback path.
            template_rendered.send(
                app,
                _async_wrapper=app.ensure_sync,
                template=template,
                context=context,
            )
        finally:
            # Close the Jinja iterator on normal completion, on a contained
            # error, and when the client disconnects (GeneratorExit).
            render.close()

    return stream_with_context(generate())


def stream_template(
    template_name_or_list: str | Template | list[str | Template],
    **context: t.Any,
) -> t.Iterator[str]:
    """Render a template by name with the given context as a stream.
    This returns an iterator of strings, which can be used as a
    streaming response from a view.

    The template is loaded and its first chunk is produced before the
    iterator is returned. If that stage fails, the error is handled by
    Flask's normal request error handling, so no partial response is sent.
    If rendering fails after the first chunk has been committed, one
    diagnostic is logged with the template location and the stream is
    closed; the ``template_rendered`` signal is only sent when the whole
    template renders successfully.

    :param template_name_or_list: The name of the template to render. If
        a list is given, the first name to exist will be rendered.
    :param context: The variables to make available in the template.

    .. versionadded:: 2.2

    .. versionchanged:: 3.2
        Template loading and first-chunk output are committed as a
        rollback-able stage. Failures after the first chunk are logged as
        a single locatable diagnostic and close the stream instead of
        propagating after partial output was sent.
    """
    ctx = app_ctx._get_current_object()
    template = ctx.app.jinja_env.get_or_select_template(template_name_or_list)
    return _stream(ctx, template, context)


def stream_template_string(source: str, **context: t.Any) -> t.Iterator[str]:
    """Render a template from the given source string with the given
    context as a stream. This returns an iterator of strings, which can
    be used as a streaming response from a view.

    See :func:`stream_template` for the failure and signal semantics of
    the rollback-able first-chunk stage.

    :param source: The source code of the template to render.
    :param context: The variables to make available in the template.

    .. versionadded:: 2.2

    .. versionchanged:: 3.2
        First-chunk output is produced before the iterator is returned,
        and failures after the first chunk are logged once and close the
        stream.
    """
    ctx = app_ctx._get_current_object()
    template = ctx.app.jinja_env.from_string(source)
    return _stream(ctx, template, context)
