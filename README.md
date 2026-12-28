python - <<'PY'
from pathlib import Path

path = Path("README.md")
content = path.read_text(encoding="utf-8")

marker = "## Quick start with Docker"

if marker in content:
    raise SystemExit("[INFO] README already updated. No changes made.")

heading = "## System architecture"

if heading not in content:
    raise SystemExit("[ERROR] Expected heading not found. No changes made.")

intro = """# Hybrid RAG for Khmer Documents

A Retrieval-Augmented Generation (RAG) system designed to answer questions in Khmer using verified evidence from Cambodian education policy documents.

The project combines lexical search, semantic retrieval, hybrid ranking, local language model inference and evidence-based answer validation.

## Project objectives

- Develop a document-based question-answering system for Khmer.
- Compare lexical, semantic and hybrid retrieval methods.
- Generate answers grounded in verified document passages.
- Provide source citations and PDF page references.
- Reduce unsupported answers through evidence validation.
- Provide a reproducible development environment using Docker.

## Key features

- Khmer document question answering.
- Character-trigram lexical retrieval.
- BGE-M3 semantic retrieval.
- Hybrid lexical and semantic ranking.
- Local answer generation using Qwen 2.5 3B.
- Evidence-based answer validation and abstention.
- Source citations with PDF page references.
- Interactive Streamlit interface.
- Dockerized application and AI inference services.
- Automatic initialization of missing AI models.
- Persistent AI model storage.

## Quick start with Docker

Docker is the recommended installation method for team members who want to run the existing question-answering application.

### Prerequisites

- Git
- Docker Desktop or Docker Engine with Docker Compose
- Internet connectivity for the initial setup
- Sufficient memory and disk space for AI inference

Python and Ollama do not need to be installed directly on the host machine.

### 1. Clone the repository

```bash
git clone https://github.com/reaksaitc/Hybrid-RAG-KH-documents.git
cd Hybrid-RAG-KH-documents
```

Use the branch containing the Docker configuration until it has been merged into the default branch.

### 2. Build and start the application

```bash
docker compose up -d --build
```

Docker Compose automatically:

1. Builds the Python application image.
2. Installs runtime dependencies.
3. Starts the Ollama service.
4. Checks Ollama service readiness.
5. Checks and downloads missing AI models.
6. Starts the RAG application after model initialization succeeds.

The first installation requires downloading Docker images and AI models. Subsequent startups reuse the existing images and persistent model volume.

### 3. Open the application

Visit:

**http://localhost:8501**

Choose a retrieval method and submit a question in Khmer.

Example question:

> តើកំណែទម្រង់ទី៥ ផ្តោតលើការងារអ្វី?

Expected answer:

> ការងារអធិការកិច្ច

Expected source: Education Strategic Plan, PDF page 12.

### 4. Verify service status

```bash
docker compose ps -a
```

Expected services:

| Service | Expected status | Responsibility |
|---|---|---|
| rag-app | Running | Streamlit and RAG workflow |
| ollama | Healthy | AI model inference |
| ollama-init | Exited (0) | One-time model initialization |

The initialization service exiting successfully is expected behavior.

## Docker architecture

```mermaid
flowchart TD
    User["User browser"] <-->|"localhost:8501"| App
    subgraph Docker["Docker Compose environment"]
        App["RAG application<br/>Python + Streamlit"]
        Ollama["Ollama inference service"]
        Init["Temporary model initialization"]
        Volume[("Persistent model volume")]

        App <-->|"HTTP API :11434"| Ollama
        Init -->|"Check and pull missing models"| Ollama
        Ollama <--> Volume
    end
    Volume --- BGE["BGE-M3"]
    Volume --- Qwen["Qwen 2.5 3B"]
```

The application and Ollama are independent services connected through an internal Docker network.

Only the Streamlit application port is published to the host machine. Ollama remains accessible through the internal Docker network.

The initialization service uses the existing Ollama image and exits after both required models are available.

### Startup workflow

```mermaid
flowchart TD
    Start["Docker Compose up"] --> Ollama["Start Ollama"]
    Ollama --> Health["Wait for health check"]
    Health --> Check{"Required models available?"}
    Check -->|Yes| Ready["Reuse existing models"]
    Check -->|No| Pull["Download missing models"]
    Pull --> Ready
    Ready --> Init["Initialization completes"]
    Init --> App["Start RAG application"]
    App --> Browser["Open localhost:8501"]
```

## Technology stack

| Technology | Responsibility |
|---|---|
| Python 3.12 | Application development |
| Streamlit | Interactive user interface |
| NumPy | Numerical and vector computations |
| Scikit-learn | Lexical retrieval and normalization |
| BGE-M3 | Semantic embeddings |
| Qwen 2.5 3B | Answer generation |
| Ollama | Local AI model inference |
| Docker | Application packaging and isolation |
| Docker Compose | Service orchestration |
| JSONL | Reviewed document passages |
| PyMuPDF | PDF preprocessing |
| Tesserocr | Khmer OCR preprocessing |
| Sentence Transformers | Alternative local embedding backend |

## AI model specifications

The following specifications were observed from the installed Ollama models.

| Specification | BGE-M3 | Qwen 2.5 3B |
|---|---|---|
| Architecture | BERT | Qwen2 |
| Parameters | 566.70M | 3.1B |
| Context length | 8,192 | 32,768 |
| Embedding dimension | 1,024 | 2,048 |
| Quantization | F16 | Q4_K_M |
| Model size | Approximately 1.2 GB | Approximately 1.9 GB |
| Responsibility | Semantic retrieval | Answer generation |

## Alternative local installation

For developers who prefer running the application directly on their machine, the original native Python workflow remains supported.

### Create a Python environment

```bash
python -m venv .venv
```

Windows Git Bash:

```bash
source .venv/Scripts/activate
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

The full development environment includes OCR and Sentence Transformers dependencies. Additional system libraries may be required depending on the operating system.

### Install and initialize Ollama

Install Ollama from https://ollama.com/ and ensure its service is running.

```bash
ollama pull bge-m3
ollama pull qwen2.5:3b
```

### Run Streamlit

```bash
python -m streamlit run app.py
```

Open http://localhost:8501.

## Environment configuration

The Ollama connection is centralized in `src/config.py`.

| Environment | OLLAMA_BASE_URL |
|---|---|
| Native development | http://127.0.0.1:11434 |
| Docker Compose | http://ollama:11434 |
| External inference service | Configurable endpoint |

This allows the same RAG source code to work in different environments without changing its retrieval or generation algorithms.

"""

content = intro + content[content.index(heading):]

content = content.replace(
    "The [architecture overview](README.md#architecture) shows the running services.",
    "The [Docker architecture](#docker-architecture) shows the running services."
)

content = content.replace(
    "Local HTTP on `127.0.0.1:11434`",
    "Configurable HTTP endpoint"
)

content = content.replace(
    "├── PROJECT_STRUCTURE.md                   File map and dataset relationships\n",
    ""
)

content = content.replace(
    "├── requirements.txt                       Python dependencies",
    """├── requirements.txt                       Full development dependencies
├── requirements-runtime.txt               Lightweight Docker dependencies
├── Dockerfile                             Application image instructions
├── compose.yaml                           Docker service orchestration
├── .dockerignore                          Docker build exclusions"""
)

content = content.replace(
    "│   ├── prepare.py",
    "│   ├── config.py                          Centralized Ollama configuration\n│   ├── prepare.py"
)

appendix = """

## Docker management commands

Run these commands from the project root.

| Command | Responsibility |
|---|---|
| `docker compose up -d --build` | Build and start the system |
| `docker compose ps -a` | Inspect all project services |
| `docker compose logs -f rag-app` | Inspect application logs |
| `docker compose logs ollama-init` | Inspect model initialization |
| `docker compose logs -f ollama` | Inspect AI inference logs |
| `docker compose exec ollama ollama list` | List installed AI models |
| `docker compose stop` | Stop project containers |
| `docker compose start` | Start existing project containers |
| `docker compose down` | Remove project containers and network |
| `docker compose build rag-app` | Rebuild the application image |

After changing application source code, rebuild the application image before testing the updated implementation:

```bash
docker compose up -d --build
```

### Persistent model storage

Docker stores the AI models in the `ollama_models` named volume.

Normal container restarts and `docker compose down` preserve this volume.

**Warning:** Running `docker compose down -v` removes the model volume and requires the models to be downloaded or imported again.

Do not delete the volume unless intentionally resetting model storage.

## Troubleshooting

| Problem | Recommended action |
|---|---|
| Docker Engine unavailable | Start Docker Desktop |
| Image download interrupted | Check internet connectivity and retry |
| Docker registry DNS failure | Check the network or use another stable connection |
| Missing AI models | Inspect the ollama-init logs |
| Application fails to start | Inspect the rag-app logs |
| Ollama unavailable | Check container health and Ollama logs |
| Port 8501 already occupied | Stop the conflicting application or change the host port |
| Slow inference | Check CPU, RAM and available GPU resources |
| Changes not reflected | Rebuild the application image |

### Check Docker registry connectivity

```bash
curl -I --connect-timeout 15 https://registry-1.docker.io/v2/
```

A `401 Unauthorized` response indicates that the registry is reachable.

## Implementation status

| Component | Status |
|---|---|
| Khmer reviewed document corpus | Implemented |
| Lexical retrieval | Implemented |
| BGE-M3 retrieval through Ollama | Implemented |
| Hybrid retrieval | Implemented |
| Qwen answer generation | Implemented |
| Citation and numeric validation | Implemented |
| Streamlit interface | Implemented |
| Docker application image | Built and tested |
| Ollama container | Tested |
| Internal container communication | Tested |
| Persistent AI model storage | Implemented |
| Automatic model initialization | Tested with existing models |
| Initial Docker end-to-end test | Passed |
| Fresh-volume automatic model download | Not yet tested |
| Dedicated backend API | Planned |
| Dedicated frontend | Planned |
| Public online deployment | Planned |

## Current limitations

- The demo currently searches 17 reviewed passages, not the complete source-document collection.
- The evaluation corpus is small and has already influenced development.
- Initial functionality testing does not establish comprehensive answer accuracy.
- The lightweight Docker image supports the existing question-answering demo, but excludes OCR preprocessing and the standalone Sentence Transformers backend.
- Automatic model initialization has been tested with existing models, not a completely empty model volume.
- The Ollama image currently uses the latest tag and should be pinned for final reproducibility.
- GPU acceleration is not explicitly configured in the current Docker Compose file.
- Inference speed depends on the available hardware.
- Model licenses and hosting requirements should be reviewed before public deployment.
- The application is currently exposed only to the local host.

## Development roadmap

- [x] Establish the original working RAG baseline.
- [x] Configure a reproducible application environment.
- [x] Containerize the RAG application.
- [x] Containerize the Ollama inference service.
- [x] Configure persistent AI model storage.
- [x] Implement automatic model initialization.
- [x] Verify initial Docker integration.
- [ ] Verify installation on a fresh environment.
- [ ] Audit and improve the core RAG algorithms.
- [ ] Expand reviewed Khmer document coverage.
- [ ] Conduct independent retrieval and answer evaluation.
- [ ] Develop a dedicated backend API.
- [ ] Develop a dedicated frontend.
- [ ] Integrate and optimize the complete system.
- [ ] Prepare final deployment.

## Project approach

The project prioritizes evidence-grounded Khmer question answering, reproducible engineering and transparent evaluation.

Docker provides the application infrastructure, while retrieval, augmentation, generation and validation determine the intelligence and reliability of the RAG system.
"""

content = content.rstrip() + "\n" + appendix

path.write_text(content, encoding="utf-8")

print("[SUCCESS] README.md updated.")
print("[SUCCESS] Existing technical documentation preserved.")
print(f"[INFO] Total lines: {len(content.splitlines())}")
PY