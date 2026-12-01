FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements-deploy.txt .
RUN pip install -r requirements-deploy.txt
COPY . .
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 7860
CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "7860"]
