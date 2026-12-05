FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY json_logger.py train_model.py drift_detection.py ./
COPY tests/ ./tests/
ENV PYTHONUNBUFFERED=1 LOG_DIR=/app/logs MODEL_DIR=/app/models
CMD ["python", "train_model.py"]
