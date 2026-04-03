FROM python:3.11-slim

WORKDIR /app

# System deps for Pillow/WEBP support
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 libwebp-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# Create outputs dir
RUN mkdir -p outputs

EXPOSE 8000

# Fix: original CMD pointed to `main:app` (root main.py has no FastAPI app object)
# Correct entrypoint is api.main:app
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
