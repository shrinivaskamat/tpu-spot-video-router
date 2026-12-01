FROM python:3.12-slim

WORKDIR /app
COPY src/ ./src/

ENV PORT=8080
EXPOSE 8080

CMD ["python3", "-m", "src.server", "--port", "8080"]
