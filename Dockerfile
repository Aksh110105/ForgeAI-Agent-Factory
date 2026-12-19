FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 8501

# Default: FastAPI generic chat runner. Override CMD to run Streamlit UI:
# docker run -p 8501:8501 forgeai streamlit run streamlit_app.py --server.address 0.0.0.0
CMD ["uvicorn", "src.runner:app", "--host", "0.0.0.0", "--port", "8000"]
