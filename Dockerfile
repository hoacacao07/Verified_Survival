# VeriSurv runtime image (SPEC section 11). Raw data is never copied in.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=7860

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 1000 verisurv
COPY --chown=verisurv ingestion/ ingestion/
COPY --chown=verisurv backend/ backend/
COPY --chown=verisurv app/ app/
COPY --chown=verisurv data/codebook.json data/codebook.json
COPY --chown=verisurv artifacts/ artifacts/
RUN mkdir -p /srv/traces && chown verisurv /srv/traces

USER verisurv
EXPOSE 7860
# One worker keeps memory inside a 512 MB host.
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
