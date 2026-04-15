"""
Entry point — run the orchestrator locally.

Usage:
  cd multi-agent-ai-pipeline
  cp .env.example .env   # fill in your API key
  python agent-orchestrator/main.py

Then try:
  curl -X POST http://localhost:8000/pipeline/run \\
       -H "Content-Type: application/json" \\
       -d '{"topic": "AI agents in 2025", "content_format": "blog"}'
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn
from shared.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "src.api:app",
        host="0.0.0.0",
        port=settings.ORCHESTRATOR_PORT,
        reload=True,
        app_dir=str(Path(__file__).parent),
    )
