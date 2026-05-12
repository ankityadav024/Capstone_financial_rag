FROM python:3.12-slim

WORKDIR /app

# Install dependencies

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy project files

COPY . .

# Expose ports

EXPOSE 8000
EXPOSE 8501

# Run FastAPI + Streamlit

CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port 8000 & streamlit run frontend/main.py --server.port 8501 --server.address 0.0.0.0"]
