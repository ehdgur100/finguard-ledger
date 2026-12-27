# 프론트엔드 정적 빌드 단계
FROM node:22-alpine AS frontend-build
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# 백엔드 API 및 ONNX 추론 실행 단계
FROM python:3.12-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend:/app

RUN pip install --no-cache-dir \
    fastapi "uvicorn[standard]" "sqlalchemy>=2.0" "pydantic>=2.0" \
    numpy scikit-learn onnxruntime "psycopg[binary]>=3.2" "redis>=5.0" "confluent-kafka>=2.5"

COPY backend/ ./backend/
COPY --from=frontend-build /ui/dist ./frontend/dist

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
