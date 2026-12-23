# Dockerfile. It tells Docker how to package Cloud-Chain into a self-contained 
# application image that can run on another machine or cloud server.

# - Image = packaged blueprint.
# - Container = running instance of that blueprint.

# Production Dockerfile for Cloud-Chain (Python 3.12-slim + Microsoft ODBC Driver 18)
FROM python:3.12-slim
# Why slim?
# It avoids unnecessary operating-system packages, 
# keeping the resulting image smaller.
ARG INSTALL_LOCAL_EMBEDDINGS=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ACCEPT_EULA=Y \
    DEBIAN_FRONTEND=noninteractive \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Install system dependencies + Microsoft ODBC Driver 18 for SQL Server
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gnupg2 \
    ca-certificates \
    unixodbc \
    unixodbc-dev \
    && mkdir -p /usr/share/keyrings \
    && curl -fsSL https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
    && curl -fsSL https://packages.microsoft.com/config/debian/12/prod.list > /etc/apt/sources.list.d/mssql-release.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends msodbcsql18 \
    && apt-get purge -y --auto-remove curl gnupg2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-cloud.txt requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && if [ "$INSTALL_LOCAL_EMBEDDINGS" = "true" ]; then \
         pip install --no-cache-dir -r requirements.txt; \
       else \
         pip install --no-cache-dir -r requirements-cloud.txt; \
       fi

COPY .streamlit ./.streamlit
COPY data/policy ./data/policy
COPY data/cache ./data/cache
COPY scripts ./scripts
COPY src ./src
COPY pyproject.toml README.md ./

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)" || exit 1

CMD ["streamlit", "run", "src/ui.py", "--server.port=8501", "--server.address=0.0.0.0"]
