# Semiconductor Sourcing Risk Workflow

A small LangGraph prototype showing a four-agent consulting workflow:

1. **Researcher** turns supplied mock knowledge into traceable evidence items.
2. **Analyst** evaluates the risks and recommends mitigations.
3. **Critic** checks evidence links, priorities, mitigations, owners, and validation steps.
4. **Report** produces a client-ready brief only when the critic approves.

If the critic finds gaps, its feedback is written into the shared graph state and
the analyst runs again. The loop is bounded to two revisions; an unapproved
analysis stops without producing a report.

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
python workflow.py
```

## Test

```sh
python -m unittest -v
```
