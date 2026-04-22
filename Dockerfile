FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
# mlruns and models are copied in if pre-trained artifacts exist
COPY mlruns/ ./mlruns/
COPY models/ ./models/

EXPOSE 8001

ENV MLFLOW_TRACKING_URI=http://host.docker.internal:5050

CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8001"]
