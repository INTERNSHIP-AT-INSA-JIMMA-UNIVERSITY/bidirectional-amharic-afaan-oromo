FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV MPLBACKEND=Agg

COPY api/requirements.txt /app/api/requirements.txt

RUN pip install --upgrade pip && \
    pip install -r /app/api/requirements.txt

COPY . /app

EXPOSE 7860

CMD ["sh", "-c", "python -m api.download_model && uvicorn api.main:app --host 0.0.0.0 --port 7860"]
