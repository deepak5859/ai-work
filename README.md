# Semiconductor Sourcing Risk Workflow

A LangGraph prototype showing a four-agent consulting workflow with Groq-powered
analysis and persistent Chroma retrieval:

1. **Researcher** embeds supplied mock knowledge into a local Chroma collection
   and retrieves relevant, traceable evidence for the client question.
2. **Analyst** sends the retrieved evidence and any critic feedback to a Groq
   chat model for a structured risk assessment and recommendations.
3. **Critic** checks evidence links, priorities, mitigations, owners, and validation steps.
4. **Report** produces a client-ready brief only when the critic approves.

If the critic finds gaps, its feedback is written into the shared graph state and
the analyst runs again. The loop is bounded to two revisions; an unapproved
analysis stops without producing a report.

Chroma persists its vector database in `chroma_db/` by default. It uses its
default local `all-MiniLM-L6-v2` embedding function; the model is downloaded on
first use. Set `CHROMA_DB_DIR` to change the database location. Groq is used for
generation only; no Groq API key is needed for embeddings.

## Workflow graph

![Workflow graph](workflow.jpg)

Diagram source: [workflow.mmd](workflow.mmd).

The included semiconductor knowledge is illustrative mock input, not verified
market intelligence or live research. Replace `MOCK_KNOWLEDGE` in `workflow.py`
with sourced, supplier-specific information before relying on recommendations.

## Run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# cp .env.example .env
# Add your Groq API key to .env before running:
python workflow.py
```

You can change the Groq model with `GROQ_MODEL` in `.env`. Keep `.env` private;
it is excluded from Git.

## Test

```sh
python -m unittest -v
```

Tests use mocked Groq and Chroma interfaces, so they do not require a Groq API
key or download an embedding model.
