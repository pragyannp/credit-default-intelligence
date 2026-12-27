# docker build -t credit-intelligence .
# docker run --rm -v ./data/raw:/app/data/raw:ro -v credit:/app/artifacts credit-intelligence all     (read, tune, learn and test, once)
# docker run --rm -p 8000:8000 -v credit:/app/artifacts credit-intelligence                           (the web service)
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV CREDIT_HOME=/app PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN pip install --no-cache-dir --no-deps . && useradd --create-home app && mkdir -p artifacts reports && chown app artifacts reports
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
ENTRYPOINT ["python", "-m", "credit_intelligence"]
CMD ["serve", "--host", "0.0.0.0"]
