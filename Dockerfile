FROM python:3.11-slim

WORKDIR /app

COPY shared/ ./shared/
COPY agent-researcher/src/ ./agent_researcher/src/
COPY agent-summarizer/src/ ./agent_summarizer/src/
COPY agent-content-generator/src/ ./agent_content_generator/src/

COPY agent-orchestrator/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY agent-orchestrator/ ./agent-orchestrator/

ENV PYTHONPATH=/app
EXPOSE 9000

CMD ["uvicorn", "agent-orchestrator.src.api:app", "--host", "0.0.0.0", "--port", "9000"]
