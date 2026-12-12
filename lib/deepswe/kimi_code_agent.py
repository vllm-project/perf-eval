"""Pier agent that runs Kimi Code CLI (kimi-code) against an OpenAI-compatible vLLM server.

KVV's DeepSWE benchmark runs on Pier with kimi-code >= 0.29.0, which Pier does not ship. KVV doesn't
publish its adapter. This one is adapted from the InferenceX adapter
(Jasen2201/InferenceX release kimik3-atom-kvv-20261104, scripts/deepswe/kimi_code_agent.py) with
four changes:

- kimi-code is pinned by version and sha256 and has no default. 0.29.0 and earlier read reasoning
  only from `reasoning_content` and drop vLLM's `reasoning`, so use 0.29.1 or later.
- ripgrep is installed at image build. kimi-code's Grep and Glob tools otherwise download it at run
  time, which fails in DeepSWE's no-network task containers. The archive and its sha256 are the ones
  kimi-code itself pins (rgLocator.ts: RG_VERSION 15.0.0, x86_64-unknown-linux-musl).
- The model name and max_context_size default to K3.1 Pro served at 1M context. run_deepswe.py
  passes the values the server reports.
- The effort is set only as the model's default_effort. The InferenceX config also sets
  `[thinking] effort = "max"`, which makes kimi-code 0.29.1 send effort "high" on every request.

Each task runs non-interactively (prompt mode forces kimi-code's `auto` permission):

    kimi -p "<instruction>" --output-format stream-json

The agent reaches the model through Pier's egress proxy (squid), which allows CONNECT only to port
443; serve the model on port 443 (plain HTTP). Give base_url as the host's IP: squid's DNS can map
the host's own name to loopback.
"""

from __future__ import annotations

import json
import re
from urllib.parse import urlparse

from pier.agents.installed.base import (
    BaseInstalledAgent,
    NonZeroAgentExitCodeError,
    with_prompt_template,
)
from pier.environments.base import BaseEnvironment
from pier.models.agent.context import AgentContext
from pier.models.agent.install import AgentInstallSpec, InstallStep
from pier.models.agent.network import NetworkAllowlist

KIMI_HOME = "/installed-agent/kimi-home"
OUTPUT = "kimi.jsonl"

# kimi-code pins this archive in rgLocator.ts (same in 0.29.1 through 0.43.1) and downloads it from
# its own mirror. GitHub serves the same archive; the sha256 check makes the two interchangeable.
RG_ARCHIVE = "ripgrep-15.0.0-x86_64-unknown-linux-musl"
RG_SHA256 = "253ad0fd5fef0d64cba56c70dccdacc1916d4ed70ad057cc525fcdb0c3bbd2a7"
RG_URLS = (
    f"https://code.kimi.com/kimi-code/rg/{RG_ARCHIVE}.tar.gz",
    f"https://github.com/BurntSushi/ripgrep/releases/download/15.0.0/{RG_ARCHIVE}.tar.gz",
)
# Errors kimi-code's Grep/Glob tools return when rg is missing and its own download fails (rgLocator.ts).
RG_ERROR = re.compile(
    r"ripgrep \(rg\) is not available|Failed to download ripgrep|Ripgrep archive checksum mismatch"
    r"|ripgrep was installed to .* but failed to run"
)


def _fetch(url: str, dest: str) -> str:
    """Shell snippet: download url to dest with curl, else python3."""
    return (
        f"(command -v curl >/dev/null && curl -fsSL -o {dest} {url}) || "
        f"python3 -c \"import urllib.request; urllib.request.urlretrieve('{url}', '{dest}')\""
    )


class KimiCode(BaseInstalledAgent):
    SUPPORTS_ATIF = False

    def __init__(
        self,
        *args,
        base_url: str = "",
        model: str = "moonshotai/Kimi-K3.1-Pro",
        effort: str = "max",
        max_context_size: int = 1048576,
        kimi_version: str = "",
        kimi_sha256: str = "",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if not base_url:
            raise ValueError("kimi-code agent needs base_url (the model server's /v1 URL)")
        if not kimi_version or not kimi_sha256:
            raise ValueError("kimi-code agent needs kimi_version and kimi_sha256")
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._effort = effort
        self._max_context_size = int(max_context_size)
        self._kimi_version = str(kimi_version)
        self._kimi_sha256 = str(kimi_sha256)

    @staticmethod
    def name() -> str:
        return "kimi-code"

    def get_version_command(self) -> str | None:
        return "/usr/local/bin/kimi --version && /usr/local/bin/rg --version"

    def install_spec(self) -> AgentInstallSpec:
        # Pier bakes these steps into the agent image build, which has network, before setup().
        kimi_url = f"https://code.kimi.com/kimi-code/binaries/{self._kimi_version}/kimi-code-linux-x64"
        kimi = (
            f"{_fetch(kimi_url, '/usr/local/bin/kimi')}; "
            f"echo '{self._kimi_sha256}  /usr/local/bin/kimi' | sha256sum -c -; "
            "chmod 0755 /usr/local/bin/kimi"
        )
        rg_tgz = f"/tmp/{RG_ARCHIVE}.tar.gz"
        rg = (
            f"({_fetch(RG_URLS[0], rg_tgz)} || {_fetch(RG_URLS[1], rg_tgz)}); "
            f"echo '{RG_SHA256}  {rg_tgz}' | sha256sum -c -; "
            f"tar -xzf {rg_tgz} -C /tmp; "
            f"install -m 0755 /tmp/{RG_ARCHIVE}/rg /usr/local/bin/rg; "
            f"rm -rf {rg_tgz} /tmp/{RG_ARCHIVE}"
        )
        return AgentInstallSpec(
            agent_name=self.name(),
            version=f"{self._kimi_version}+rg15.0.0",
            steps=[InstallStep(user="root", run=f"set -e; {kimi}; {rg}")],
            verification_command=self.get_version_command(),
        )

    def network_allowlist(self) -> NetworkAllowlist:
        host = urlparse(self._base_url).hostname
        return NetworkAllowlist(domains=[host] if host else [])

    def _config_toml(self) -> str:
        q = json.dumps  # TOML basic strings accept JSON string escapes
        return "\n".join(
            [
                'default_model = "k3"',
                'default_permission_mode = "yolo"',
                "telemetry = false",
                "",
                "[providers.k3server]",
                'type = "kimi"',
                f"base_url = {q(self._base_url)}",
                'api_key = "EMPTY"',
                "",
                '[models."k3"]',
                'provider = "k3server"',
                f"model = {q(self._model)}",
                f"max_context_size = {self._max_context_size}",
                'capabilities = ["thinking", "always_thinking", "image_in", "tool_use"]',
                'support_efforts = ["low", "high", "max"]',
                # The effort goes here only. kimi-code treats `[thinking] effort = "max"` as a stale UI
                # pick and replaces it, and that value wins over default_effort: setting both sends
                # "high" (measured with effort_matrix.sh, 0.29.1).
                f"default_effort = {q(self._effort)}",
                "",
                "[thinking]",
                "enabled = true",
                'keep = "all"',
                "",
            ]
        )

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.exec(command="mkdir -p /installed-agent", user="root")
        cfg = self.logs_dir / "kimi-config.toml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(self._config_toml())
        await environment.exec(command=f"mkdir -p {KIMI_HOME}", user="root")
        await environment.upload_file(cfg, f"{KIMI_HOME}/config.toml")
        await environment.exec(command=f"chmod -R a+rwX {KIMI_HOME}", user="root")
        await super().setup(environment)

    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        prompt = self.logs_dir / "instruction.md"
        prompt.write_text(instruction)
        await environment.upload_file(prompt, "/installed-agent/instruction.md")
        env = self.build_process_env()
        env["KIMI_CODE_HOME"] = KIMI_HOME
        try:
            await self.exec_as_agent(
                environment,
                command=(
                    '/usr/local/bin/kimi -p "$(cat /installed-agent/instruction.md)" '
                    f"--output-format stream-json </dev/null >/logs/agent/{OUTPUT} 2>/logs/agent/kimi.stderr"
                ),
                env=env,
            )
        finally:
            # kimi.stderr only says e.g. "provider.connection_error"; the cause is in kimi-code's log.
            await environment.exec(
                command=f"cp -r {KIMI_HOME}/logs /logs/agent/kimi-logs 2>/dev/null || true", user="root"
            )
        out = self.logs_dir / OUTPUT
        if not out.exists() or not out.read_text().strip():
            raise NonZeroAgentExitCodeError("kimi-code produced no output")

    def populate_context_post_run(self, context: AgentContext) -> None:
        """kimi-code's stream-json carries no token usage; record turn, tool-call and Grep-failure counts."""
        out = self.logs_dir / OUTPUT
        if not out.exists():
            return
        turns = tool_calls = rg_missing = 0
        for line in out.read_text().splitlines():
            if RG_ERROR.search(line):
                rg_missing += 1
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("role") == "assistant":
                turns += 1
                tool_calls += len(msg.get("tool_calls") or [])
        summary = {"assistant_turns": turns, "tool_calls": tool_calls, "rg_missing_errors": rg_missing}
        (self.logs_dir / "kimi-summary.json").write_text(json.dumps(summary))
        context.metadata = {**(context.metadata or {}), **summary}
