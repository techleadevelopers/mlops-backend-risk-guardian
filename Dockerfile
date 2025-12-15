# Base
FROM python:3.12-slim

# Diretório de trabalho
WORKDIR /app

# Copia requirements e instala libs
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia código Python
COPY . .

# Porta
EXPOSE 8000

# Comando para rodar FastAPI
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
