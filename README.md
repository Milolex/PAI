# PAI — Local AI Router

> Building a 100% local, private, open-source Personal Artificial Intelligence (PAI), designed to evolve and learn alongside its user.

Módulo inicial de **PAI**: un enrutador de IA **100 % local, offline y open source**, ligero y extensible. Clasifica cualquier contexto por complejidad y urgencia en `BAJA PRIORIDAD`, `MEDIANA PRIORIDAD` o `ALTA PRIORIDAD` en **~15–30 ms en CPU** — sin GPU, sin PyTorch y sin depender de APIs externas.

## Características principales

- **Arquitectura híbrida en 2 capas:**
  - **Capa 1 — Heurística (`< 1 ms`):** normalización Unicode, detección de código no trivial, trazas de error, códigos `ERR-/ORA-`, razonamiento cuantitativo y deducción multi-restricción.
  - **Capa 2 — Semántica ONNX (`~15 ms` en CPU):** embeddings multilingües locales (`paraphrase-multilingual-MiniLM-L12-v2`, 384d, Apache 2.0) con carga `offline-first` y caché de índice en disco.
- **Aprendizaje incremental seguro (Active Learning):**
  - Feedback en caliente (`:teach`) con deduplicación semántica (`coseno >= 0.94`) y límite FIFO por clase.
  - Cola automática de revisión (`:review`) para casos con baja confianza (`< 70 %`) o baja similitud (`< 0.38`).
  - Memoria aprendida almacenada por separado (`config/learned_examples.json`, ignorada en Git para proteger tus prompts privados).
- **Desacoplado para crecer:** contratos `ContextAnalyzer`, `EmbeddingBackend` y `RouteProvider` listos para conectar LLMs locales (Ollama), RAG local o proveedores externos.

## Estructura del proyecto

```text
local-ai-router/
├── .github/workflows/ci.yml        # CI automático (Python 3.9, 3.11, 3.12)
├── benchmarks/
│   ├── cases.json                  # 20 casos generales
│   ├── adversarial_cases.json      # 12 casos trampa / adversariales
│   └── eval_suite.py               # Evaluador reproducible (--all)
├── config/
│   ├── rules.json                  # Umbrales, pesos y rutas configurables
│   ├── semantic_examples.json      # Ejemplos semánticos base
│   └── learned_examples.example.json
├── src/local_ai_router/
│   ├── analyzers/                  # base, embeddings, heuristic, semantic, hybrid
│   ├── providers/                  # RouteProvider + LocalDryRunProvider
│   ├── cli.py                      # CLI + consola interactiva (REPL)
│   ├── config.py                   # Carga y validación estricta de configuración
│   ├── exceptions.py               # Excepciones de dominio
│   ├── learning.py                 # LearningStore + ReviewQueue (escritura atómica)
│   ├── models.py                   # Dataclasses inmutables y Enum Priority
│   └── router.py                   # Orquestador AIRouter
├── tests/                          # 37 pruebas unitarias e integración
├── Dockerfile                      # Contenedor ligero no-root (CPU)
├── docker-compose.yml
├── main.py
└── pyproject.toml
```

## Instalación rápida

```bash
git clone https://github.com/Milolex/PAI.git
cd PAI

python3 -m venv .venv
source .venv/bin/activate

# Modo completo (Heurística + Embeddings ONNX locales)
pip install -e ".[semantic]"

# (Opcional) Modo ultra-ligero sin dependencias externas (solo Heurística)
pip install -e .
```

> La primera vez que ejecutes el modo híbrido/semántico se descargará una sola vez el modelo ONNX (`~220 MB`) en `.cache/models/`. A partir de ahí opera **100 % offline**.

## Uso en consola

### Modo interactivo (recomendado)
```bash
.venv/bin/python main.py -v
```
Comandos disponibles dentro de la sesión:
- `:teach baja|media|alta [texto]` — enseña en caliente el último contexto o el texto indicado.
- `:review` — revisa casos dudosos capturados automáticamente (`1=BAJA`, `2=MEDIANA`, `3=ALTA`, `d=Descartar`, `s=Saltar`).
- `:stats` — muestra estadísticas de memoria aprendida y cola de revisión.
- `:multi` — entrada multilínea hasta escribir `END`.
- `:verbose` / `:json` / `:config` / `:help` / `:quit`.

### Comandos directos (CLI)
```bash
.venv/bin/python main.py -v "Tu contexto aquí"
.venv/bin/python main.py --json "Tu contexto aquí"
.venv/bin/python main.py --only-priority --no-auto-review "Hola"
.venv/bin/python main.py --mode heuristic -v "Tu contexto aquí"
.venv/bin/python main.py --teach alta "Ejemplo propio de alta prioridad"
.venv/bin/python main.py --review
.venv/bin/python main.py --stats
```

## Pruebas y Benchmarks

```bash
# Suite unitaria e integración (37 pruebas, sin descarga de modelos)
.venv/bin/python -m unittest discover -s tests -v

# Benchmark completo offline (32 casos: 20 generales + 12 adversariales)
.venv/bin/python benchmarks/eval_suite.py --all
```

## Docker (opcional)

```bash
docker compose run --rm ai-router
```

> **Nota para macOS (Apple Silicon):** para desarrollo diario en Macs de 8 GB de RAM se recomienda ejecutar en `.venv` nativo (y Ollama nativo en fases futuras) para aprovechar el hardware directamente sin el consumo de memoria de la VM de Docker.

## Licencia

Distribuido bajo licencia [MIT](LICENSE).
