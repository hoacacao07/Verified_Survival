# Sandbox for arm A (SPEC 10). LLM-written Python runs here, never in the app.
# Run only as: docker run --network none --read-only --memory ... --cpus ... (see run_arm_a.py)
FROM python:3.13-slim
RUN pip install --no-cache-dir pandas==2.3.3 numpy==2.5.5 scipy==1.18.1 pyarrow==27.0.0 \
    scikit-learn==1.9.1 lifelines==0.30.3
RUN useradd --create-home --uid 1000 sandbox
ENV MPLCONFIGDIR=/tmp OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
USER sandbox
WORKDIR /tmp
