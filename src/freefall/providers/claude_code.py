"""Claude Code provider: plans through the user's own `claude` CLI.

`claude-code:` runs the Claude Code CLI the user already installed and signed
in with (`claude auth login`), in headless print mode with streaming JSON on
stdin and stdout. It plays the same role as `chatgpt:` (providers/chatgpt.py)
does for the Codex CLI.

Note: Anthropic's terms do not let third-party apps route requests through a
Claude Free, Pro or Max plan. This adapter is for personal use of your own
CLI on your own machine; if `claude` is signed in with an API key (or
`apiKeyHelper`), requests are billed to that key instead.

Boundary, mirroring the Codex provider:

- `claude` is found in the usual install folders, then absolute PATH folders,
  or taken from an absolute `claude_bin` / FREEFALL_CLAUDE_BIN. The file and
  its folder must pass `chatgpt.trusted_executable`. Never installed or
  downloaded by Freefall.
- It runs with a trimmed environment (no API keys from the brain), an empty
  working folder, and locked down: no built-in tools (`--tools ""`), no MCP
  servers (`--strict-mcp-config`), no user/project settings, hooks, plugins,
  skills or CLAUDE.md (`--safe-mode`, `--setting-sources ""`), no slash
  commands, and no session saved to disk. The init event must report zero
  tools and zero MCP servers, or the step fails closed.
- Freefall never reads the CLI's credentials; the CLI signs in by itself.
- The reply is plain text: command lines go through the same LineParser,
  safety gate and mode as every other text provider.

Each `stream()` call is one fresh `claude -p` process with one user message,
so no history is kept. To hide CLI start-up, the next process is started
ahead of time with the same command line and waits for its input.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from . import chatgpt
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

SIGN_IN_HINT = "Run `claude auth login` in Terminal (or start `claude` once and sign in)."
INSTALL_HINT = (
    "Freefall could not find a trusted Claude Code CLI. Install it yourself (see docs.claude.com/claude-code), "
    "sign in, or set claude_bin / FREEFALL_CLAUDE_BIN to its absolute path."
)
# Where the CLI keeps its own settings and sign-in; never a key.
_CONFIG_VARS = ("CLAUDE_CONFIG_DIR",)
EFFORTS = {"low", "medium", "high", "xhigh", "max"}


def find_claude(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    """Absolute path to the user's `claude`, or None. Looks only; never installs."""
    if chatgpt.ownership_issue():
        return None
    env = os.environ if env is None else env
    explicit = (getattr(config, "claude_bin", "") or env.get("FREEFALL_CLAUDE_BIN") or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        return chatgpt.trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    for folder in [*chatgpt._candidate_dirs(home or Path.home()), *chatgpt._path_dirs(env)]:
        if folder in seen or not chatgpt._safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = chatgpt.trusted_executable(os.path.join(folder, "claude"))
        if found:
            return found
    return None


def child_env(claude: str, env: dict[str, str] | None = None) -> dict[str, str]:
    """Trimmed environment (no API keys), plus where Claude Code keeps its config."""
    env = os.environ if env is None else env
    out = chatgpt.child_env(claude, env)
    out.update({k: env[k] for k in _CONFIG_VARS if k in env})
    return out


def launch_argv(claude: str, system: str, model: str = "", effort: str = "") -> list[str]:
    """The locked-down `claude -p` command line for one planner turn."""
    argv = [
        claude,
        "-p",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",  # required by stream-json output
        "--include-partial-messages",
        "--tools",
        "",
        "--strict-mcp-config",
        "--safe-mode",
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--system-prompt",
        system,
    ]
    if model:
        argv += ["--model", model]
    if effort:
        argv += ["--effort", effort]
    return argv


def build_user_message(messages: Sequence[Message], images: Sequence[Frame]) -> tuple[str, dict]:
    """(system prompt, one stream-json user message). Images go inline as base64."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    content: list[dict] = [
        {"type": "image", "source": {"type": "base64", "media_type": f.mime, "data": f.b64()}} for f in images
    ]
    content.append({"type": "text", "text": text or "Look at the screen and choose the next commands."})
    msg = {"type": "user", "message": {"role": "user", "content": content}}
    return system, msg


# ------------------------------------------------------------------ process pool
class _Proc:
    def __init__(self, proc: asyncio.subprocess.Process):
        self.proc = proc
        self.err: list[str] = []
        self.err_task = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        assert self.proc.stderr
        while line := await self.proc.stderr.readline():
            self.err = (self.err + [line.decode("utf-8", "replace").rstrip()])[-5:]

    def stderr_tail(self) -> str:
        return " | ".join(self.err[-3:])[-400:]

    async def kill(self) -> None:
        p = self.proc
        if p.returncode is None:
            try:
                p.kill()
                await p.wait()
            except ProcessLookupError:
                pass
        chatgpt._LIVE_PIDS.discard(p.pid)
        self.err_task.cancel()


async def _spawn(argv: list[str], cwd: str | None, env: dict[str, str]) -> _Proc:
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=32 * 1024 * 1024,
        )
    except OSError as exc:
        raise ProviderError(f"could not start the Claude Code CLI ({exc.strerror or exc})") from exc
    chatgpt._LIVE_PIDS.add(proc.pid)  # killed at exit with the Codex leftovers
    return _Proc(proc)


# One idle process per command line, on the loop that started it.
_SPARE: dict[tuple[str, ...], tuple[asyncio.AbstractEventLoop, _Proc]] = {}


async def _take(argv: list[str], cwd: str | None, env: dict[str, str]) -> _Proc:
    loop = asyncio.get_running_loop()
    spare = _SPARE.pop(tuple(argv), None)
    if spare and spare[0] is loop and spare[1].proc.returncode is None:
        return spare[1]
    if spare:
        await spare[1].kill()
    return await _spawn(argv, cwd, env)


async def _prestart(argv: list[str], cwd: str | None, env: dict[str, str]) -> None:
    key = tuple(argv)
    if key in _SPARE:
        return
    try:
        proc = await _spawn(argv, cwd, env)
    except ProviderError:
        return
    old = _SPARE.get(key)
    _SPARE[key] = (asyncio.get_running_loop(), proc)
    if old:
        await old[1].kill()


async def close_all() -> None:
    for key, (_, proc) in list(_SPARE.items()):
        _SPARE.pop(key, None)
        await proc.kill()


# ------------------------------------------------------------------------ provider
class ClaudeCodeProvider:
    """Plans with the user's own Claude Code CLI."""

    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(
        self,
        model: str = "",
        *,
        claude_bin: str | None = None,
        workdir: str | None = None,
        effort: str = "low",
        prestart: bool = True,
        turn_timeout_s: float = 90.0,
    ):
        self.model = "" if model in ("", "default") else model
        self.name = f"claude-code:{self.model or 'default'}"
        self.claude_bin = claude_bin
        self.workdir = workdir
        self.effort = effort if effort in EFFORTS else ""
        self.prestart = prestart
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()
        self._last_system: str | None = None

    def _ready(self) -> tuple[str, dict[str, str]]:
        if not self.claude_bin:
            raise ProviderError(chatgpt.ownership_issue() or INSTALL_HINT)
        if self.workdir:
            Path(self.workdir).mkdir(mode=0o700, parents=True, exist_ok=True)
        return self.claude_bin, child_env(self.claude_bin)

    async def warm(self) -> None:
        """Start a process for the last system prompt seen, so the next request
        skips CLI start-up. Nothing about the screen is sent."""
        if self._last_system is None or not self.prestart:
            return
        claude, env = self._ready()
        await _prestart(launch_argv(claude, self._last_system, self.model, self.effort), self.workdir, env)

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        claude, env = self._ready()
        system, user_msg = build_user_message(messages, images)
        self._last_system = system
        argv = launch_argv(claude, system, self.model, self.effort)
        p = await _take(argv, self.workdir, env)
        finished = False
        sent_text = False
        try:
            assert p.proc.stdin and p.proc.stdout
            try:
                p.proc.stdin.write((json.dumps(user_msg, separators=(",", ":")) + "\n").encode())
                await p.proc.stdin.drain()
                p.proc.stdin.close()
            except (BrokenPipeError, ConnectionResetError) as exc:
                raise ProviderError("the Claude Code CLI closed its input" + self._tail(p)) from exc
            if self.prestart:
                # Next turn's process starts now, while this one thinks.
                asyncio.ensure_future(_prestart(argv, self.workdir, env)).add_done_callback(
                    lambda t: t.cancelled() or t.exception()
                )
            deadline = asyncio.get_running_loop().time() + self.turn_timeout_s
            while True:
                if deadline - asyncio.get_running_loop().time() <= 0:
                    raise TimeoutError
                async with asyncio.timeout_at(deadline):
                    line = await p.proc.stdout.readline()
                if not line:
                    raise ProviderError("the Claude Code CLI stopped mid-turn" + self._tail(p))
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(ev, dict):
                    continue
                kind = ev.get("type")
                if kind == "system" and ev.get("subtype") == "init":
                    # Fail closed: this process must have nothing it could act with.
                    if ev.get("tools") or ev.get("mcp_servers"):
                        raise ProviderError(
                            "the Claude Code CLI started with tools or MCP servers on, so Freefall stopped the step"
                        )
                    if ev.get("apiKeySource") not in (None, "none"):
                        pass  # signed in with an API key: fine, billed to that key
                    self.timing.mark_headers()
                elif kind == "stream_event":
                    e = ev.get("event") or {}
                    et = e.get("type")
                    if et == "content_block_start":
                        block = e.get("content_block") or {}
                        if block.get("type") in ("tool_use", "server_tool_use"):
                            raise ProviderError("Claude tried to use a tool, which Freefall does not allow")
                    elif et == "content_block_delta":
                        d = e.get("delta") or {}
                        if d.get("type") == "text_delta" and isinstance(d.get("text"), str) and d["text"]:
                            self.timing.mark_token()
                            sent_text = True
                            yield d["text"]
                    elif et == "message_start":
                        usage = (e.get("message") or {}).get("usage") or {}
                        self.timing.input_tokens = usage.get("input_tokens", self.timing.input_tokens)
                    elif et == "message_delta":
                        usage = e.get("usage") or {}
                        self.timing.output_tokens = usage.get("output_tokens", self.timing.output_tokens)
                elif kind == "result":
                    finished = True
                    if ev.get("is_error") or ev.get("subtype") != "success":
                        msg = str(ev.get("result") or ev.get("subtype") or "error")[:200]
                        low = msg.lower()
                        if "login" in low or "auth" in low or "api key" in low:
                            msg += f". {SIGN_IN_HINT}"
                        raise ProviderError(f"Claude Code error: {msg}")
                    if not sent_text and isinstance(ev.get("result"), str) and ev["result"].strip():
                        self.timing.mark_token()
                        yield ev["result"].strip() + "\n"
                    break
        except TimeoutError as exc:
            raise ProviderError(f"the Claude Code turn took longer than {self.turn_timeout_s:.0f} s") from exc
        finally:
            if not finished:
                # Stopped (Esc twice, a new utterance, an error): stop the CLI too.
                try:
                    asyncio.ensure_future(p.kill()).add_done_callback(lambda t: t.cancelled() or t.exception())
                except RuntimeError:
                    pass
            else:
                chatgpt._LIVE_PIDS.discard(p.proc.pid)
            self.timing.mark_done()

    @staticmethod
    def _tail(p: _Proc) -> str:
        t = p.stderr_tail()
        return f": {t}" if t else ""


def create(model: str, config: Any) -> ClaudeCodeProvider:
    data_dir = Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser()
    return ClaudeCodeProvider(
        model,
        claude_bin=find_claude(config),
        workdir=str(data_dir / "claude-code-workdir"),
        effort=getattr(config, "claude_effort", "low"),
    )
