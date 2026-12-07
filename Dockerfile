FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py ./
COPY alz_knn_model.pkl alz_nb_model.pkl model_features.pkl ./
COPY dataset/ ./dataset/
COPY templates/ ./templates/
COPY static/ ./static/
COPY figures/ ./figures/

ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "gunicorn app:app --bind 0.0.0.0:${PORT:-7860} --workers 2 --threads 2 --timeout 120"]
