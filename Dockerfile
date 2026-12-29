FROM node:22-bookworm-slim AS frontend

WORKDIR /app
# npm ci installs what package-lock.json pins; `npm install` resolved the
# ranges afresh on every build.
COPY package.json package-lock.json ./
RUN npm ci
COPY index.html vite.config.ts tsconfig.json server.ts ./
COPY src/ src/
# The UI (dist/) and the gateway (dist/server.cjs), as `npm run build` makes
# them: here, where esbuild - a dev dependency - is installed at its pin.
RUN npm run lint && npm run build


FROM python:3.13-slim-bookworm AS runtime

# Reuse Node 22 + npm directly from the frontend stage (no curl | bash).
COPY --from=frontend /usr/local/bin/node /usr/local/bin/node
COPY --from=frontend /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -sf ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm && \
    ln -sf ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx && \
    apt-get update && apt-get install -y --no-install-recommends ca-certificates libstdc++6 && \
    node --version && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# RFC 0012 §3.3: XeLaTeX toolchain for target-document assembly
# (Cyrillic-capable), each package at its version - tex-packages.txt, which
# the e2e job of CI installs too, on this same Debian.
COPY tex-packages.txt /tmp/
RUN apt-get update && grep -v '^#' /tmp/tex-packages.txt | \
    xargs apt-get install -y --no-install-recommends && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Graphviz (`dot`) for overlap-free vector block-diagram / flowchart PDF rendering.
RUN apt-get update && apt-get install -y --no-install-recommends \
    graphviz djvulibre-bin tesseract-ocr tesseract-ocr-rus && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY package.json package-lock.json ./
RUN npm ci --omit=dev

COPY src/ src/
# Skill packs (RFC 0006): the API loads skills/*.yaml from the working directory.
COPY skills/ skills/
# Verified plugin packages are discovered here; their entry points execute only
# in the subprocess sandbox. Trusted public keys live in KAE_DATA_DIR.
COPY plugins/ plugins/
COPY --from=frontend /app/dist dist/
COPY bin/docker-entrypoint.sh bin/

RUN mkdir -p /data/ssd

ENV NODE_ENV=production
ENV PYTHONPATH=/app
ENV KAE_SSD_PATH=/data/ssd
# The entrypoint runs uvicorn; stop server.ts from racing it for port 8000.
ENV KAE_SPAWN_BACKEND=0

EXPOSE 3000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD node -e "fetch('http://127.0.0.1:3000/').then(r=>process.exit(r.status<500?0:1)).catch(()=>process.exit(1))"

# Both servers, each stopping the container when it stops (see the script).
CMD ["bash", "bin/docker-entrypoint.sh"]


# Linux/arm64 tests use the same Python, native libraries and XeLaTeX as the
# engine. This target is selected explicitly by docker-compose.test.yml and
# never mounts production documents or starts the API/gateway.
FROM runtime AS test

COPY requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY tests/ tests/
COPY benchmark/ benchmark/
COPY colab/kaggle-runner/runner.ipynb colab/kaggle-runner/runner.ipynb

ENV KAE_DATA_DIR=/tmp/kae-test/data
ENV KAE_SSD_PATH=/tmp/kae-test/ssd
ENV KAE_PLUGINS_DIR=""
RUN mkdir -p /tmp/kae-test/data /tmp/kae-test/ssd /reports

CMD ["python", "-m", "pytest", "tests/unit", "tests/contract", "-q", "--asyncio-mode=auto", "--junitxml=/reports/unit-contract.xml"]


# Keep an ordinary `docker compose build kae` on the production runtime, even
# though the explicit test target is declared above.
FROM runtime AS production
