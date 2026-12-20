# ASTRA Headless CLI, API & Verification Container
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    QT_QPA_PLATFORM=offscreen \
    ASTRA_DISABLE_ONBOARDING=1 \
    ASTRA_DISABLE_VOICE=1

WORKDIR /app

# Minimal system libraries required by PySide6 / OpenGL / SciPy in headless mode
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libegl1 \
    libxkbcommon0 \
    libdbus-1-3 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN python -m pip install --upgrade pip \
    && pip install -r requirements.txt

COPY . .

# Ensure writable runtime directories exist
RUN mkdir -p /app/outputs /app/logs /app/.cache

CMD ["python", "-m", "pytest", "tests/test_smoke.py", "-q"]
