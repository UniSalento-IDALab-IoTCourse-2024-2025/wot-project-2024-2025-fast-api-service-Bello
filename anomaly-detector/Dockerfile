FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir torch>=2.0.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8003

CMD ["uvicorn", "anomaly_main:app", "--host", "0.0.0.0", "--port", "8003"]
