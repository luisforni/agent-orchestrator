# Agent Orchestrator

Punto de entrada del pipeline. Coordina los tres agentes especializados (Researcher → Summarizer → Content Generator) y expone un único endpoint REST para ejecutar el flujo completo. Soporta dos motores de orquestación: CrewAI para pipelines secuenciales directos y LangGraph para flujos con estado persistente.

## Funcionamiento

1. Recibe la petición con tema, formato, estilo e idioma
2. Selecciona el motor de orquestación (`crewai` o `langgraph`)
3. Crea los tres agentes y las tareas encadenadas
4. Ejecuta el pipeline: Researcher → Summarizer → Content Generator
5. Devuelve los resultados de las tres etapas y el tiempo de ejecución

## Motores de orquestación

### CrewAI (por defecto)
Crea tres agentes y tres tareas con contexto encadenado. El resultado de cada tarea se pasa automáticamente como contexto a la siguiente mediante `context=[prev_task]`. Simple y directo.

### LangGraph
Implementa el mismo flujo como un grafo de estado (`StateGraph`). Cada nodo representa un agente. El estado (`PipelineState`) se propaga entre nodos y puede inspeccionarse o reanudarse en cualquier punto.

## API

### `GET /health`

```json
{
  "status": "ok",
  "agent": "orchestrator",
  "provider": "groq",
  "model": "llama-3.3-70b-versatile"
}
```

### `GET /pipeline/status`

```json
{
  "status": "ready",
  "provider": "groq",
  "model": "llama-3.3-70b-versatile",
  "agents": ["researcher", "summarizer", "content-generator"]
}
```

### `POST /pipeline/run`

```json
{
  "topic": "impacto de la IA en el empleo",
  "content_format": "blog",
  "summary_style": "bullets",
  "language": "es",
  "engine": "crewai"
}
```

Respuesta:

```json
{
  "topic": "impacto de la IA en el empleo",
  "engine": "crewai",
  "provider": "groq",
  "model": "llama-3.3-70b-versatile",
  "elapsed_seconds": 47.3,
  "research": "## Informe de investigación...",
  "summary": "• La IA automatizará...",
  "content": "# La IA y el Empleo..."
}
```

| Campo | Valores | Por defecto |
|---|---|---|
| `content_format` | `blog`, `report`, `social` | `blog` |
| `summary_style` | `bullets`, `narrative`, `technical` | `bullets` |
| `engine` | `crewai`, `langgraph` | `crewai` |
| `language` | código ISO (en, es, pt, fr, de…) | `en` |

## Estructura

```
agent-orchestrator/
├── src/
│   ├── __init__.py
│   ├── api.py        # FastAPI: /health, /pipeline/status, /pipeline/run
│   ├── crew.py       # Motor CrewAI: run_pipeline_crewai()
│   └── graph.py      # Motor LangGraph: run_pipeline_graph(), PipelineState
├── requirements.txt
└── Dockerfile
```

### `api.py`

| Elemento | Descripción |
|---|---|
| `PipelineRequest` | Modelo Pydantic con validación de los parámetros de entrada |
| `PipelineResponse` | Modelo con los resultados de las tres etapas + metadata |
| `run_pipeline()` | Endpoint principal; despacha al motor seleccionado |

### `crew.py`

| Función | Descripción |
|---|---|
| `run_pipeline_crewai(topic, content_format, summary_style, language)` | Crea los tres agentes CrewAI, encadena las tareas con `context=[]`, ejecuta el crew secuencial y agrega la sección `**Sources:**` con URLs reales al contenido final |

### `graph.py`

| Elemento | Descripción |
|---|---|
| `PipelineState` | TypedDict con todos los campos del estado: topic, research, summary, content, messages |
| `research_node` | Nodo que invoca el LLM con las herramientas de búsqueda |
| `summarize_node` | Nodo que recibe el estado con `research` y genera el resumen |
| `generate_content_node` | Nodo que recibe el estado con `summary` y genera el contenido final |
| `run_pipeline_graph()` | Construye el grafo, lo compila, ejecuta con el estado inicial y agrega la sección `**Sources:**` con URLs reales al contenido final |

## Variables de entorno

| Variable | Descripción | Por defecto |
|---|---|---|
| `LLM_PROVIDER` | Proveedor LLM | `openai` |
| `LLM_MODEL` | Modelo específico | — |
| `RESEARCHER_URL` | URL interna del agente researcher | `http://localhost:9001` |
| `SUMMARIZER_URL` | URL interna del agente summarizer | `http://localhost:9002` |
| `CONTENT_GENERATOR_URL` | URL interna del agente content-generator | `http://localhost:9003` |

## Ejecución local

```bash
pip install -r requirements.txt
PYTHONPATH=.. uvicorn agent-orchestrator.src.api:app --port 9000 --reload
```

## Docker

```bash
docker build -t agent-orchestrator .
docker run -p 9000:9000 --env-file ../.env agent-orchestrator
```
