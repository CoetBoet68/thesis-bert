FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Use the matching PyTorch CPU wheel for the production Linux x86-64 image.
# Other architectures resolve their own wheel from the normal requirements.
RUN set -eu; \
    if [ "$(uname -m)" = x86_64 ]; then \
        python -m pip install --no-cache-dir "https://download-r2.pytorch.org/whl/cpu/torch-2.9.1%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=7417d8c565f219d3455654cb431c6d892a3eb40246055e14d645422de13b9ea1"; \
    fi; \
    python -m pip install --no-cache-dir -r requirements.txt; \
    python -m pip check; \
    python -c "import platform, torch; assert platform.machine() != 'x86_64' or torch.version.cuda is None"

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
