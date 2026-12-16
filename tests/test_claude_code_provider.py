"""`claude-code:` provider: the user's own Claude Code CLI. Never runs the real CLI."""

from freefall.cli import _key_vendor
from freefall.config import Config
from freefall.providers import claude_code, get_provider
from freefall.providers.base import Message
from freefall.types import Frame


def test_registry_and_no_key():
    p = get_provider("claude-code:", Config())
    assert p.name == "claude-code:default"
    assert get_provider("claude-cli:haiku", Config()).model == "haiku"
    assert _key_vendor("claude-code:haiku") is None


def test_launch_argv_is_locked_down():
    argv = claude_code.launch_argv("/bin/claude", "SYS", "haiku", "low")
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--setting-sources") + 1] == ""
    for flag in ("--strict-mcp-config", "--safe-mode", "--disable-slash-commands", "--no-session-persistence"):
        assert flag in argv
    assert argv[argv.index("--system-prompt") + 1] == "SYS"


def test_child_env_drops_api_keys():
    env = {"HOME": "/h", "PATH": "/usr/bin", "ANTHROPIC_API_KEY": "sk-x", "CLAUDE_CONFIG_DIR": "/c"}
    out = claude_code.child_env("/usr/bin/true", env)
    assert "ANTHROPIC_API_KEY" not in out and out["CLAUDE_CONFIG_DIR"] == "/c"


def test_user_message_carries_images_and_text():
    system, msg = claude_code.build_user_message(
        [Message("system", "S"), Message("user", "Task")], [Frame(b"\xff\xd8jpeg", 4, 4, 0.0)]
    )
    assert system == "S"
    content = msg["message"]["content"]
    assert content[0]["type"] == "image" and content[-1] == {"type": "text", "text": "Task"}
