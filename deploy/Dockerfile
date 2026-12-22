# Build from the repository root: docker build -f deploy/Dockerfile -t dpi6g .
FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/rajibdash/AI-Based-DPI-6G-traffic" \
      org.opencontainers.image.description="AI-based, payload-free deep packet inspection for 6G programmable networks" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.authors="Rajib Dash"

# CPU-only PyTorch: the default Linux build adds several GB of GPU files.
# Its own layer, so that code changes do not download it again.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[pcap]"

# Unprivileged user; models and captures live in /data.
RUN useradd --create-home dpi && install -d -o dpi -g dpi /data
USER dpi
WORKDIR /data
ENTRYPOINT ["dpi6g"]
