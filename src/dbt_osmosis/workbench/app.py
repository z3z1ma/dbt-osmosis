# pyright: reportMissingImports=false
import argparse
import decimal
import html
import http.client
import os
import pathlib
import sys
import typing as t
import urllib.parse
from collections import OrderedDict
from datetime import date, datetime
from textwrap import dedent
from types import SimpleNamespace

import dbt.config.profile as dbt_profile
import feedparser
import pandas as pd
import streamlit as st
from dbt_common.clients.system import get_env
from dbt_common.context import set_invocation_context
from streamlit import session_state as state
from streamlit_elements_fluence import elements, event, sync

from dbt_osmosis.core.config import (
    DbtConfiguration,
    create_dbt_project_context,
    discover_profiles_dir,
    discover_project_dir,
)
from dbt_osmosis.core.config import (
    DbtProjectContext as DbtProject,
)
from dbt_osmosis.core.sql_operations import compile_sql_code, execute_sql_code
from dbt_osmosis.workbench.components.ai_assistant import AIAssistant
from dbt_osmosis.workbench.components.dashboard import Dashboard
from dbt_osmosis.workbench.components.editor import Editor
from dbt_osmosis.workbench.components.editor import TabName as EditorTab
from dbt_osmosis.workbench.components.feed import RssFeed
from dbt_osmosis.workbench.components.preview import Preview
from dbt_osmosis.workbench.components.profiler import Profiler
from dbt_osmosis.workbench.components.renderer import Renderer

if sys.version_info >= (3, 14):
    from data_profiling import ProfileReport
else:
    from ydata_profiling import ProfileReport

st.set_page_config(page_title="dbt-osmosis Workbench", page_icon="🌊", layout="wide")

default_prompt = (
    "-- This is a scratch model\n-- it will not persist if you jump to another model\n-- you can"
    " use this to test your dbt SQL queries\n\nselect 1 as id, 'hello' as name"
)
HACKER_NEWS_RSS_URL = "https://news.ycombinator.com/rss"
FEED_REQUEST_TIMEOUT_SECONDS = 3.0
# Maximum RSS response bytes read from the external feed before failing closed.
FEED_RESPONSE_MAX_BYTES = 1_000_000
_FEED_DISABLED_HTML = (
    '<div style="padding: 10px 5px; color: #616161;">'
    "External Hacker News feed disabled. Launch with "
    "<code>dbt-osmosis workbench --enable-external-feed</code> to opt in."
    "</div>"
)
_FEED_UNAVAILABLE_HTML = (
    '<div style="padding: 10px 5px; color: #616161;">'
    "Hacker News feed unavailable. The workbench is still ready to use."
    "</div>"
)


def _get_demo_query() -> str:
    return dedent("""
    {% set payment_methods = ['credit_card', 'coupon', 'bank_transfer', 'gift_card'] %}

    with orders as (

        select * from {{ ref('stg_orders') }}

    ),

    payments as (

        select * from {{ ref('stg_payments') }}

    ),

    order_payments as (

        select
            order_id,

            {% for payment_method in payment_methods -%}
            sum(case when payment_method = '{{ payment_method }}' then amount else 0 end)
            as {{ payment_method }}_amount,
            {% endfor -%}

            sum(amount) as total_amount

        from payments

        group by order_id

    ),

    final as (

        select
            orders.order_id,
            orders.customer_id,
            orders.order_date,
            orders.status,

            {% for payment_method in payment_methods -%}

            order_payments.{{ payment_method }}_amount,

            {% endfor -%}

            order_payments.total_amount as amount

        from orders


        left join order_payments
            on orders.order_id = order_payments.order_id

    )

    select * from final
    """)


def _is_http_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
    except Exception:  # noqa: BLE001
        return False
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _parse_feed_url(feed_url: str) -> urllib.parse.ParseResult:
    try:
        parsed = urllib.parse.urlparse(feed_url)
    except Exception as exc:
        raise ValueError("Feed URL must use http or https") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Feed URL must use http or https")
    return parsed


def _safe_url(value: t.Any) -> str | None:
    url = str(value or "").strip()
    if not _is_http_url(url):
        return None
    return html.escape(url, quote=True)


def _entry_value(entry: t.Any, key: str) -> str:
    if hasattr(entry, "get"):
        value = entry.get(key, "")
    else:
        value = getattr(entry, key, "")
    return str(value or "")


def _fetch_feed_bytes(feed_url: str, timeout_seconds: float) -> bytes:
    parsed = _parse_feed_url(feed_url)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    connection_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    connection = connection_cls(parsed.hostname, parsed.port, timeout=timeout_seconds)
    try:
        connection.request("GET", path, headers={"User-Agent": "dbt-osmosis-workbench"})
        response = connection.getresponse()
        if response.status >= 400:
            raise ValueError("Feed request failed")
        feed_bytes = response.read(FEED_RESPONSE_MAX_BYTES + 1)
    finally:
        connection.close()
    if len(feed_bytes) > FEED_RESPONSE_MAX_BYTES:
        raise ValueError("Feed response exceeds maximum size")
    return feed_bytes


def _entry_html(entry: t.Any) -> str:
    title = html.escape(_entry_value(entry, "title") or "Untitled", quote=True)
    published = html.escape(_entry_value(entry, "published"), quote=True)
    link = _safe_url(_entry_value(entry, "link"))
    comments = _safe_url(_entry_value(entry, "comments"))
    title_html = (
        f'<a href="{link}" target="_blank" rel="noopener noreferrer" '
        'style="font-size: 16px; font-weight: bold; color: #FF4136; text-decoration: none;">'
        f"{title}</a>"
        if link
        else f'<span style="font-size: 16px; font-weight: bold; color: #FF4136;">{title}</span>'
    )
    comments_html = (
        '<span style="color: #FF4136;">|</span> '
        f'<a href="{comments}" target="_blank" rel="noopener noreferrer" '
        'style="color: #FF4136; text-decoration: none;">Comments</a>'
        if comments
        else ""
    )
    return dedent(
        f"""
        <div style="padding: 10px 5px 10px 5px; border-bottom: 1px solid #e0e0e0;">
            {title_html}
            <div style="font-size: 12px; color: #9e9e9e; padding-top: 3px;">{published}
            {comments_html}
            </div>
        </div>
        """
    )


def build_feed_html(
    *,
    enable_external_feed: bool,
    feed_url: str = HACKER_NEWS_RSS_URL,
    timeout_seconds: float = FEED_REQUEST_TIMEOUT_SECONDS,
    fetcher: t.Callable[[str, float], bytes] = _fetch_feed_bytes,
    parser: t.Callable[[bytes], t.Any] | None = None,
) -> str:
    if not enable_external_feed:
        return _FEED_DISABLED_HTML

    try:
        feed_bytes = fetcher(feed_url, timeout_seconds)
        parse_feed = parser or feedparser.parse
        parsed_feed = parse_feed(feed_bytes)
        if getattr(parsed_feed, "bozo", False):
            return _FEED_UNAVAILABLE_HTML
        entries = getattr(parsed_feed, "entries", [])
        feed_html = [_entry_html(entry) for entry in entries]
    except Exception:  # noqa: BLE001
        return _FEED_UNAVAILABLE_HTML

    return "".join(feed_html) or _FEED_UNAVAILABLE_HTML


def _parse_args() -> dict[str, t.Any]:
    """Parse command line arguments for the dbt-osmosis workbench.

    This function parses command line arguments to allow users to specify custom
    dbt project and profiles directories when launching the workbench. The workbench
    can be launched with custom paths like:

        streamlit run app.py -- --project-dir /path/to/project --profiles-dir /path/to/profiles

    Returns:
        A dictionary containing parsed arguments with keys 'project_dir' and 'profiles_dir'.
        Returns an empty dict if parsing fails or no arguments are provided.

    Note:
        Streamlit consumes arguments after '--', so the args are accessed from sys.argv[1:].
        The function is resilient to parsing errors and returns an empty dict in such cases.

    """
    try:
        parser = argparse.ArgumentParser(description="dbt osmosis workbench")
        _ = parser.add_argument("--profiles-dir", help="dbt profile directory")
        _ = parser.add_argument("--project-dir", help="dbt project directory")
        _ = parser.add_argument(
            "--enable-external-feed",
            action="store_true",
            help="Opt in to fetching the external Hacker News RSS feed",
        )
        args = vars(parser.parse_args(sys.argv[1:]))
    except Exception:  # noqa: BLE001
        args = {}
    return args


def _project_config_for_target(ctx: DbtProject, target_name: str) -> DbtConfiguration:
    base_config = getattr(ctx, "config", None)
    runtime_cfg = getattr(ctx, "runtime_cfg", None)

    project_dir = getattr(base_config, "project_dir", None) or getattr(
        runtime_cfg, "project_root", None
    )
    if not project_dir:
        project_dir = discover_project_dir()

    profiles_dir = getattr(base_config, "profiles_dir", None) or discover_profiles_dir(project_dir)
    vars_value = getattr(base_config, "vars", {})

    return DbtConfiguration(
        project_dir=str(project_dir),
        profiles_dir=str(profiles_dir),
        target=target_name,
        profile=getattr(base_config, "profile", None) or getattr(runtime_cfg, "profile_name", None),
        threads=getattr(base_config, "threads", None),
        vars=vars_value if isinstance(vars_value, dict) else {},
        quiet=getattr(base_config, "quiet", True),
        disable_introspection=getattr(base_config, "disable_introspection", False),
    )


def _model_nodes_for_context(ctx: DbtProject) -> list[t.Any]:
    model_nodes: list[t.Any] = []
    for node in ctx.manifest.nodes.values():
        if node.resource_type == "model" and node.package_name == ctx.runtime_cfg.project_name:
            model_nodes.append(node)
    return model_nodes


def _call_connection_cleanup(target: t.Any, method_name: str) -> None:
    method = getattr(target, method_name, None)
    if callable(method):
        try:
            method()
        except Exception as e:  # noqa: BLE001
            print(f"Could not run adapter cleanup method {method_name}: {e}")


def _close_context_connections(ctx: DbtProject) -> None:
    close = getattr(ctx, "close", None)
    if callable(close):
        try:
            close()
            return
        except Exception as e:  # noqa: BLE001
            print(f"Could not close previous dbt context: {e}")

    adapter = getattr(ctx, "adapter", None)
    connections = getattr(adapter, "connections", None)
    if connections is None:
        return
    for method_name in (
        "release",
        "cleanup_all",
        "close_all_connections",
        "clear_thread_connection",
    ):
        _call_connection_cleanup(connections, method_name)


def change_target() -> None:
    """Change the target profile"""
    set_invocation_context(get_env())
    ctx: DbtProject = state.app.ctx
    current_target = ctx.runtime_cfg.target_name
    requested_target = getattr(state, "target_name", state.app.target_name)
    if current_target == requested_target:
        state.app.target_name = current_target
        return

    print(f"Changing target to {requested_target}")
    try:
        new_ctx = create_dbt_project_context(
            config=_project_config_for_target(ctx, requested_target),
        )
    except Exception as e:  # noqa: BLE001
        state.app.ctx = ctx
        state.app.target_name = current_target
        state.target_name = current_target
        message = f"Failed to change dbt target to {requested_target!r}: {e}"
        st.error(message)
        print(message)
        return

    state.app.ctx = new_ctx
    state.app.target_name = new_ctx.runtime_cfg.target_name
    state.target_name = state.app.target_name
    state.app.model_nodes = _model_nodes_for_context(new_ctx)
    state.app.compiled_query = compile(state.app.query)
    _close_context_connections(ctx)


def inject_model() -> None:
    """Inject model into editor"""
    set_invocation_context(get_env())
    ctx: DbtProject = state.app.ctx
    if state.model is not None and state.model != "SCRATCH":
        path = os.path.join(ctx.runtime_cfg.project_root, state.model.original_file_path)
        with pathlib.Path(path).open("r") as f:
            state.app.query = f.read()
        state.app.editor.update_content("SQL", state.app.query)
    elif state.model == "SCRATCH":
        state.app.editor.update_content("SQL", default_prompt)


def save_model() -> None:
    """Save model to disk"""
    ctx: DbtProject = state.app.ctx
    if state.model is not None and state.model != "SCRATCH":
        path = os.path.join(ctx.runtime_cfg.project_root, state.model.original_file_path)
        with pathlib.Path(path).open("w") as f:
            _ = f.write(state.app.editor.get_content("SQL"))
        print(f"Saved model to {path}")


def sidebar(ctx: DbtProject) -> None:
    """Render the sidebar"""
    with st.sidebar.expander("💡 Models", expanded=True):
        st.caption(
            "Select a model to use as a starting point for your query. The filter supports typeahead. All changes are ephemeral unless you save the model.",
        )
        state.app.model = st.selectbox(
            "Select a model",
            options=["SCRATCH", *state.app.model_nodes],
            format_func=lambda node_or_str: getattr(node_or_str, "name", node_or_str),
            on_change=inject_model,
            key="model",
        )
        save, revert = st.columns(2)
        if state.app.model != "SCRATCH":
            save.button("💾 - Save", on_click=save_model, key="save_model")
        revert.button("⏮ - Revert", on_click=inject_model, key="reset_model")

    with st.sidebar.expander("💁 Profiles", expanded=True):
        st.caption(
            "Select a target used for materializing, compiling, and testing models.",
        )
        state.app.target_name = st.radio(
            f"Loaded targets from {ctx.runtime_cfg.profile_name}",
            [
                target
                for target in state.app.all_profiles[ctx.runtime_cfg.profile_name].get(
                    "outputs",
                    [],
                )
            ],
            on_change=change_target,
            key="target_name",
        )
        st.markdown(f"Current Target: **{state.app.target_name}**")

    with st.sidebar.expander("📝 Query Template"):
        st.caption(
            "This is a template query that will be used when executing SQL. The {sql} variable will be replaced with the compiled SQL.",
        )
        state.app.query_template = st.text_area(
            "SQL Template",
            value=state.app.query_template,
            height=100,
        )

    st.sidebar.write("Notes")
    st.sidebar.caption(
        "Refresh the page to reparse dbt. This is useful if any updated models or macros in your physical project on disk have changed and are not yet reflected in the workbench as refable or updated.",
    )


def compile(sql: str) -> str:
    """Compile SQL using dbt context."""
    ctx: DbtProject = state.app.ctx
    try:
        return compile_sql_code(ctx, sql).compiled_code or ""
    except Exception as e:  # noqa: BLE001
        return str(e)


def make_json_compat(v: t.Any) -> t.Any:
    """Convert a value to be safe for JSON serialization."""
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, datetime):
        return v.isoformat()
    return v


def run_query() -> None:
    """Run SQL query using dbt context.

    This mutates the state of the app.
    """
    ctx: DbtProject = state.app.ctx
    sql = state.app.compiled_query
    try:
        state.app.query_state = "running"
        resp, table = execute_sql_code(ctx, state.app.query_template.format(sql=sql))
    except Exception as error:  # noqa: BLE001
        state.app.query_state = "error"
        state.app.query_adapter_resp = str(error)
        state.app.query_result_columns = []
    else:
        state.app.query_state = "success"
        state.app.query_adapter_resp = resp
        output = [
            OrderedDict(zip(table.column_names, (make_json_compat(v) for v in row)))  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
            for row in table.rows  # pyright: ignore[reportUnknownVariableType]
        ]
        state.app.query_result_df = pd.DataFrame(output)
        state.app.query_result_columns = [
            {"field": c, "headerName": c.upper()} for c in t.cast("tuple[str]", table.column_names)
        ]
        state.app.query_result_rows = output


def build_profile_report(minimal: bool = True) -> ProfileReport:
    """Build a profile report for a given dataframe.

    Use the profiling package supported by this Python version.
    """
    return ProfileReport(state.app.query_result_df, minimal=minimal)


def convert_profile_report_to_html(profile: ProfileReport) -> str:
    """Convert a profile report to HTML."""
    return profile.to_html()


def run_profile(minimal: bool = True) -> None:
    """Run a profile report and return the HTML report."""
    if not state.app.query_result_df.empty:
        state.app.profile_html = convert_profile_report_to_html(build_profile_report(minimal))


def _new_dashboard_app() -> SimpleNamespace:
    """Create the workbench app namespace and dashboard components."""
    board = Dashboard()
    return SimpleNamespace(
        model="SCRATCH",
        dashboard=board,
        editor=Editor(board, 0, 0, 6, 11, minW=3, minH=3, compile_action=compile),
        renderer=Renderer(board, 6, 0, 6, 11, minW=3, minH=3),
        preview=Preview(board, 0, 11, 12, 9, minW=3, minH=3, query_action=run_query),
        profiler=Profiler(board, 0, 20, 8, 9, minW=3, minH=3, prof_action=run_profile),
        ai_assistant=AIAssistant(board, 8, 20, 4, 9, minW=3, minH=3),
        feed=RssFeed(board, 12, 20, 4, 9, minW=3, minH=3),
    )


def _apply_dashboard_initial_state(app: SimpleNamespace) -> None:
    """Copy component initial state into st.session_state.app."""
    for value in vars(app).copy().values():
        if isinstance(value, Dashboard.Item):
            for key, state_val in value.initial_state().items():
                setattr(app, key, state_val)


def _workbench_paths(args: dict[str, t.Any]) -> tuple[str, str]:
    """Return project and profiles directories for the workbench."""
    proj_dir = args.get("project_dir") or discover_project_dir()
    prof_dir = args.get("profiles_dir") or discover_profiles_dir()
    return t.cast("str", proj_dir), t.cast("str", prof_dir)


def _initial_query_for_project(project_dir: str) -> str:
    """Return the initial workbench SQL for a project path."""
    if project_dir.rstrip(os.path.sep).endswith(("demo_sqlite", "demo_duckdb")):
        return _get_demo_query()
    return default_prompt


def _initialize_app(args: dict[str, t.Any]) -> SimpleNamespace:
    """Initialize st.session_state.app for the first workbench render."""
    app = _new_dashboard_app()
    _apply_dashboard_initial_state(app)
    state.app = app

    proj_dir, prof_dir = _workbench_paths(args)
    app.all_profiles = dbt_profile.read_profile(prof_dir)
    app.query = _initial_query_for_project(proj_dir)
    app.ctx = create_dbt_project_context(
        config=DbtConfiguration(project_dir=proj_dir, profiles_dir=prof_dir),
    )
    app.target_name = app.ctx.runtime_cfg.target_name
    app.editor.tabs[EditorTab.SQL]["content"] = app.query
    app.compiled_query = compile(app.query) if app.query else ""
    app.model_nodes = _model_nodes_for_context(app.ctx)
    app.editor.update_content("SQL", app.query)
    app.feed_html = build_feed_html(enable_external_feed=bool(args.get("enable_external_feed")))
    return app


def _workbench_app(args: dict[str, t.Any]) -> SimpleNamespace:
    """Return existing workbench state or initialize it."""
    if "app" not in state:
        return _initialize_app(args)
    return state.app


def _register_dashboard_hotkeys() -> None:
    """Register dashboard keyboard shortcuts."""
    event.Hotkey("ctrl+enter", sync(), bindInputs=True, overrideDefault=True)
    event.Hotkey("command+s", sync(), bindInputs=True, overrideDefault=True)
    event.Hotkey("ctrl+shift+enter", run_query, bindInputs=True, overrideDefault=True)
    event.Hotkey("command+shift+s", run_query, bindInputs=True, overrideDefault=True)


def _render_dashboard(app: SimpleNamespace) -> None:
    """Render dashboard components."""
    with app.dashboard(rowHeight=57):
        app.editor()
        app.renderer()
        app.preview()
        app.profiler()
        app.ai_assistant()
        app.feed()


def main() -> None:
    args = _parse_args()
    st.title("dbt-osmosis 🌊")
    app = _workbench_app(args)

    ctx: DbtProject = app.ctx

    sidebar(ctx)

    with elements("dashboard"):  # pyright: ignore[reportGeneralTypeIssues]
        _register_dashboard_hotkeys()
        _render_dashboard(app)


if __name__ == "__main__":
    main()
