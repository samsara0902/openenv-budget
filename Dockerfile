FROM python:3.11-slim

LABEL maintainer="OpenEnv Hackathon"
LABEL description="Budget Optimizer OpenEnv — Personal Finance RL Environment"

# ── System ────────────────────────────────────────────────────────────────── #
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ── App ───────────────────────────────────────────────────────────────────── #
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Make directories importable
ENV PYTHONPATH=/app

# ── Default command: run baseline evaluation ─────────────────────────────── #
CMD ["python", "agent/baseline.py"]

# ── For Hugging Face Spaces (Gradio demo) ────────────────────────────────── #
# Uncomment below to launch interactive demo instead
# EXPOSE 7860
# CMD ["python", "app.py"]
