FROM python:3.11-slim

WORKDIR /app

# Dependencias del sistema para Vosk y audio
RUN apt-get update && apt-get install -y \
    wget \
    unzip \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Dependencias Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Descargar modelo Vosk grande en español durante el build
# (~1.8 GB — solo se descarga una vez al construir la imagen)
RUN wget -q https://alphacephei.com/vosk/models/vosk-model-es-0.42.zip \
    && unzip vosk-model-es-0.42.zip \
    && mv vosk-model-es-0.42 vosk-model \
    && rm vosk-model-es-0.42.zip

# Copiar el servidor y el pipeline
COPY main.py .

# modelo.pkl se monta como volumen en docker-compose — no se copia aquí

EXPOSE 8000

CMD ["python", "main.py"]
