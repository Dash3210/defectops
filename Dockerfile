# syntax=docker/dockerfile:1

# Stage 1: PyTorch-free serving runtime environment (/opt/venv)
FROM python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d AS serve-builder

WORKDIR /build

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip

COPY requirements.lock ./
RUN /opt/venv/bin/pip install --no-cache-dir --require-hashes --no-deps -r requirements.lock

COPY pyproject.toml README.md ./
COPY src/ ./src/

# Build wheel in system Python (isolated from /opt/venv) so setuptools>=77 never enters runtime /opt/venv
RUN pip install --no-cache-dir --upgrade pip "setuptools>=77" wheel \
    && pip wheel --no-cache-dir --no-deps --no-build-isolation -w /tmp/wheels . \
    && /opt/venv/bin/pip install --no-cache-dir --no-deps --no-index --find-links /tmp/wheels defectops \
    && test -f /opt/venv/lib/python3.10/site-packages/defectops/static/index.html \
    && test -f /opt/venv/lib/python3.10/site-packages/defectops/data/manifest.json \
    && test -f /opt/venv/lib/python3.10/site-packages/defectops/py.typed \
    && /opt/venv/bin/python -m pip uninstall -y pip setuptools wheel \
    && /opt/venv/bin/python -c "import importlib.util; assert all(importlib.util.find_spec(m) is None for m in ('torch', 'torchvision', 'onnx', 'pip', 'setuptools', 'wheel'))" \
    && rm -rf /tmp/wheels

# Stage 2: Ephemeral artifact builder (CPU PyTorch + ONNX export/quantization)
FROM python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d AS artifact-builder

WORKDIR /build

COPY requirements.lock ./
COPY pyproject.toml README.md ./
COPY src/ ./src/

# Derive a hash-free constraints file from requirements.lock so shared transitive deps
# (numpy, pillow, protobuf, ...) in the artifact builder match the runtime /opt/venv versions.
# chr(92)/chr(10) avoid shell/Dockerfile backslash-escape ambiguity inside the quoted one-liner.
RUN pip install --no-cache-dir --upgrade pip "setuptools>=77" wheel \
    && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && python -c "import pathlib; raw=pathlib.Path('requirements.lock').read_text().splitlines(); lines=[l.strip().rstrip(chr(92)).strip() for l in raw if l.strip() and not l.lstrip().startswith(('#', '--hash='))]; pathlib.Path('/tmp/constraints.txt').write_text(chr(10).join(lines) + chr(10))" \
    && pip install --no-cache-dir --no-build-isolation -c /tmp/constraints.txt "onnx==1.23.2" ".[export,serve]" \
    && rm -f /tmp/constraints.txt \
    && python -m defectops serve --prepare-only --artifacts-dir /artifacts/serve \
    && test -f /artifacts/serve/serve_manifest.json

# Stage 3: Non-root PyTorch-free runtime image
FROM python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d AS runtime

RUN groupadd --gid 10001 defectops \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin defectops \
    && mkdir -p /app \
    && chown 10001:10001 /app

# /opt/venv and /artifacts/serve stay root-owned (read-only to the unprivileged runtime user)
COPY --from=serve-builder /opt/venv /opt/venv
COPY --from=artifact-builder /artifacts/serve /artifacts/serve

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEFECTOPS_ARTIFACTS_DIR=/artifacts/serve

WORKDIR /app
USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3).read()"]

CMD ["defectops", "serve", "--host", "0.0.0.0", "--port", "8000", "--artifacts-dir", "/artifacts/serve"]
