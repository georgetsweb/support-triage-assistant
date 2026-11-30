# One image for both the API and the dashboard (docker-compose.yml starts one of each).
FROM python:3.14-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

# CPU-only PyTorch first: the default download includes GPU libraries we don't need (several GB)
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY dashboard/ dashboard/
COPY data/kb/ data/kb/
COPY data/messy_tickets.csv data/predictions.csv data/orders.csv data/
COPY docs/img/confusion_matrix.png docs/img/

# Build everything the app needs inside the image: the database, the trained model, the embedding model.
# No API key is needed for this; it's only read at run time from .env.
RUN python src/ingest.py \
 && python src/classifier.py \
 && python -c "import sys; sys.path.insert(0, 'src'); import rag; rag.retrieve('warm up')"

EXPOSE 8000 8501
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
