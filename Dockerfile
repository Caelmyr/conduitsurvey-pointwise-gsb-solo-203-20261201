FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CONDUIT_DATA=/data CONDUIT_BIND=0.0.0.0 CONDUIT_PORT=8080
WORKDIR /opt/conduit
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt
COPY conduit ./conduit
COPY static ./static
RUN useradd --system --uid 11706 conduit && install -d -o conduit -g conduit /data
USER conduit
EXPOSE 8080
CMD ["python", "-m", "conduit.web"]
