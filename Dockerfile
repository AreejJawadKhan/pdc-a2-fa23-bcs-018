FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir fastapi "uvicorn[standard]" python-multipart pillow
COPY app/main.py /app/main.py
# model.pt and metrics.json are produced by the Kaggle run and downloaded into the build context by Jenkins
COPY model.pt metrics.json /app/
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
