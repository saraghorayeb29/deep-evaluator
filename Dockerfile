# One image for the Deep Evaluator judge with either backend; the backend is a CLI flag.
# No key or endpoint is baked in: they come as environment variables at `docker run` time.
FROM node:22-bookworm-slim

ARG CODEX_VERSION=0.179.0
ARG CLAUDE_AGENT_SDK_VERSION=0.2.202

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g "@openai/codex@${CODEX_VERSION}" \
    && npm cache clean --force \
    && git config --system safe.directory '*' \
    && mkdir -m 1777 /judge

COPY pyproject.toml README.md /src/
COPY experiments /src/experiments
COPY studies /src/studies
# claude-agent-sdk ships its own Claude Code CLI binary.
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir "/src" "claude-agent-sdk==${CLAUDE_AGENT_SDK_VERSION}" \
    && rm -rf /src

# Run as any non-root user (`--user "$(id -u):$(id -g)"`): Claude Code refuses bypassed permissions as root.
ENV PATH=/opt/venv/bin:$PATH HOME=/judge
WORKDIR /judge
USER node
ENTRYPOINT ["deep-evaluator"]
