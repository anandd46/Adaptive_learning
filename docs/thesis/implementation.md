# Implementation

The platform is implemented using a modern full-stack architecture.

## Stack
- **Backend:** FastAPI, Python, SQLAlchemy, PostgreSQL, Neo4j, Qdrant
- **Frontend:** React, TypeScript, Vite, TailwindCSS
- **ML/AI:** Scikit-learn, SHAP, OpenAI/Anthropic APIs

## Production Isolation
The research framework is fundamentally isolated from the production environment via Feature Flags (`RESEARCH_DATA_COLLECTION_ENABLED=false`).
