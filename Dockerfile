# Reproducible environment: docker build -t hps . && docker run --rm -it hps
FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc git && rm -rf /var/lib/apt/lists/*
WORKDIR /hps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir git+https://github.com/nasa/pysa \
 && pip install --no-cache-dir --no-deps git+https://github.com/nasa/hybridq
COPY . .
ENV HYBRIDQ_DISABLE_CPP_CORE=1
RUN python fast_qaoa.py --build
CMD ["python", "-m", "pytest", "-q", "tests/"]
