"""CLI entry point — `mimo-pal {ask,brief,journal,tools,version}`."""

from __future__ import annotations

import asyncio
import json as _json
import sys
from typing import Any

import click
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .agent import Agent
from .brief import collect, synthesize
from .config import Settings
from .journal import append_entry, make_entry, reflect
from .llm import LLMClient, LLMError
from .tools import REGISTRY

DEFAULT_AGENT_SYSTEM_ID = (
    "Kamu asisten harian yang membantu dengan info terkini. "
    "Pakai tools yang tersedia kalau butuh data fresh (waktu, cuaca, harga crypto, web, RSS, kalkulasi). "
    "Setelah kumpulkan info, jawab ringkas dan langsung ke poin dalam bahasa user. "
    "Jangan bikin asumsi soal data — selalu pakai tool. Tanpa basa-basi, tanpa emoji."
)


@click.group()
@click.version_option(__version__, prog_name="mimo-pal")
def main() -> None:
    """mimo-pal — daily-life CLI agent powered by Xiaomi MiMo V2.5 Pro."""


@main.command(name="version")
def version_cmd() -> None:
    """Print version + active config."""
    s = Settings.load()
    console = Console()
    table = Table(title=f"mimo-pal {__version__}", show_header=False, box=None)
    table.add_row("base_url", s.base_url)
    table.add_row("model", s.model)
    table.add_row("api_key", "set" if s.api_key else "[red]missing[/red]")
    table.add_row("locale", s.locale)
    table.add_row("location", s.location)
    table.add_row("max_iters", str(s.max_iters))
    table.add_row("rss_feeds", "\n".join(s.rss_feeds))
    table.add_row("journal_path", s.journal_path)
    console.print(table)


@main.command(name="tools")
def tools_cmd() -> None:
    """List registered tools."""
    console = Console()
    t = Table(title="Registered tools")
    t.add_column("name", style="cyan")
    t.add_column("description")
    for tool in REGISTRY.values():
        t.add_row(tool.name, tool.description)
    console.print(t)


@main.command()
@click.argument("question", nargs=-1, required=True)
@click.option("--locale", default=None, help="id or en (default from MIMO_LOCALE)")
@click.option("--max-iters", type=int, default=None, help="max ReAct iterations")
@click.option("--show-trace/--no-trace", default=False, help="print tool calls")
@click.option("--tools", "tool_names", default=None, help="comma list of tool names to allow")
def ask(
    question: tuple[str, ...],
    locale: str | None,
    max_iters: int | None,
    show_trace: bool,
    tool_names: str | None,
) -> None:
    """Ask MiMo a question with full tool access (ReAct loop)."""
    s = Settings.load()
    q = " ".join(question).strip()
    use_locale = locale or s.locale
    iters = max_iters or s.max_iters
    names = [n.strip() for n in tool_names.split(",")] if tool_names else None
    system = DEFAULT_AGENT_SYSTEM_ID if use_locale == "id" else (
        "You are a daily-life assistant. Use the available tools when you need fresh data "
        "(time, weather, crypto, web, RSS, math). After gathering info, answer concisely in the user's language. "
        "Never assume data — always use a tool. No filler, no emoji."
    )

    async def run() -> None:
        async with LLMClient(s.base_url, s.api_key, s.model, timeout=s.timeout) as llm:
            agent = Agent(
                llm,
                system=system,
                tool_names=names,
                max_iters=iters,
                temperature=s.temperature,
            )
            try:
                result = await agent.run(q)
            except LLMError as e:
                click.echo(f"LLM error: {e}", err=True)
                sys.exit(2)

        console = Console()
        if show_trace:
            for i, c in enumerate(result.tool_calls, 1):
                console.print(
                    Panel(
                        f"args: {_json.dumps(c['args'], ensure_ascii=False)}\n"
                        f"result: {c['result'][:600]}",
                        title=f"[{i}] {c['name']}",
                        border_style="dim",
                    )
                )
        console.print(Markdown(result.answer))
        console.print(f"\n[dim]iters={result.iters} tool_calls={len(result.tool_calls)}[/dim]")

    asyncio.run(run())


@main.command()
@click.option("--coins", default="bitcoin,ethereum,solana", help="comma-separated CoinGecko ids")
@click.option("--locale", default=None, help="id or en")
@click.option("--raw/--synth", default=False, help="raw collected data vs MiMo summary")
def brief(coins: str, locale: str | None, raw: bool) -> None:
    """Morning brief: weather + crypto + headlines, synthesized by MiMo."""
    s = Settings.load()
    use_locale = locale or s.locale
    coin_list = [c.strip() for c in coins.split(",") if c.strip()]
    console = Console()

    async def run() -> None:
        async with LLMClient(s.base_url, s.api_key, s.model, timeout=s.timeout) as llm:
            data = await collect(s, coins=coin_list)
            if raw:
                from .brief import render_raw
                console.print(Markdown(render_raw(data, use_locale)))
                return
            try:
                summary = await synthesize(llm, data, locale=use_locale, temperature=s.temperature)
            except LLMError as e:
                click.echo(f"LLM error: {e}", err=True)
                sys.exit(2)
            console.print(Panel(summary, title="brief", border_style="cyan"))

    asyncio.run(run())


@main.command()
@click.argument("text", nargs=-1)
@click.option("--mood", default=None, help="optional mood tag (e.g. 'tired', 'excited')")
@click.option("--tags", default="", help="comma-separated tags")
@click.option("--locale", default=None, help="id or en")
@click.option("--stdin", "use_stdin", is_flag=True, help="read entry from stdin")
def journal(
    text: tuple[str, ...],
    mood: str | None,
    tags: str,
    locale: str | None,
    use_stdin: bool,
) -> None:
    """Log a journal entry → MiMo reflects + extracts action items."""
    s = Settings.load()
    use_locale = locale or s.locale
    body = sys.stdin.read().strip() if use_stdin else " ".join(text).strip()
    if not body:
        click.echo("error: empty entry (pass text or --stdin)", err=True)
        sys.exit(1)
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    entry = make_entry(body, mood, tag_list)
    console = Console()

    async def run() -> tuple[str, list[str]]:
        async with LLMClient(s.base_url, s.api_key, s.model, timeout=s.timeout) as llm:
            return await reflect(llm, body, mood=mood, locale=use_locale, temperature=s.temperature)

    try:
        reflection, actions = asyncio.run(run())
    except LLMError as e:
        click.echo(f"LLM error: {e}", err=True)
        sys.exit(2)

    entry.reflection = reflection
    entry.actions = actions
    append_entry(s.journal_path, entry)

    console.print(Panel(reflection or "(no reflection)", title="reflection", border_style="magenta"))
    if actions:
        t = Table(title="action items", show_header=False, box=None)
        for i, a in enumerate(actions, 1):
            t.add_row(f"{i}.", a)
        console.print(t)
    console.print(f"[dim]saved → {s.journal_path}[/dim]")


def _entry() -> Any:
    return main()


if __name__ == "__main__":
    _entry()
