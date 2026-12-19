"""LangGraph workflow for mock semiconductor supplier-risk analysis."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Literal, Protocol, TypedDict

import chromadb
from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import END, START, StateGraph


MAX_REVISIONS = 2
RETRIEVAL_TOP_K = 6
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
KNOWLEDGE_COLLECTION = "semiconductor_mock_knowledge"

load_dotenv(Path(__file__).with_name(".env"))


MOCK_KNOWLEDGE: list[dict[str, str]] = [
    {
        "risk_area": "Geographic and sub-tier concentration",
        "mock_observation": (
            "A critical component may depend on a small number of fabs, "
            "regions, or sub-tier suppliers."
        ),
        "validation_needed": (
            "Map manufacturing sites and sub-tier dependencies; do not assume "
            "a supplier has independent capacity at every site."
        ),
    },
    {
        "risk_area": "Capacity allocation and long lead times",
        "mock_observation": (
            "Expansion may increase exposure to constrained capacity, allocation, "
            "and extended replenishment times."
        ),
        "validation_needed": (
            "Confirm lead times, committed allocation, capacity rights, and "
            "recovery priorities directly with suppliers."
        ),
    },
    {
        "risk_area": "Lifecycle and qualification",
        "mock_observation": (
            "Component obsolescence or a late product change can force redesign "
            "and requalification."
        ),
        "validation_needed": (
            "Check lifecycle notices, last-time-buy terms, change controls, and "
            "the time required to qualify alternates."
        ),
    },
    {
        "risk_area": "Geopolitical, trade, and regulatory exposure",
        "mock_observation": (
            "Trade restrictions or regional disruption could affect supply "
            "availability or delivery routes."
        ),
        "validation_needed": (
            "Review country-of-origin, export-control classification, sanctions "
            "exposure, and logistics routes with qualified counsel."
        ),
    },
    {
        "risk_area": "Quality, authenticity, and traceability",
        "mock_observation": (
            "Unverified distribution channels can increase exposure to "
            "counterfeit, mishandled, or nonconforming components."
        ),
        "validation_needed": (
            "Verify authorized channels, lot traceability, quality certifications, "
            "and incoming inspection controls."
        ),
    },
    {
        "risk_area": "Demand and price volatility",
        "mock_observation": (
            "Forecast changes and market pricing can create shortages, excess "
            "inventory, or unfavorable purchasing commitments."
        ),
        "validation_needed": (
            "Compare demand scenarios with supplier commitments, pricing terms, "
            "and inventory exposure."
        ),
    },
]


class Evidence(TypedDict):
    source_id: str
    risk_area: str
    mock_observation: str
    validation_needed: str


class RiskAssessment(TypedDict):
    risk_area: str
    source_id: str
    priority: str
    rationale: str
    mitigation: str
    owner: str
    validation: str


class WorkflowState(TypedDict, total=False):
    question: str
    mock_knowledge: list[dict[str, str]]
    evidence: list[Evidence]
    analysis: list[RiskAssessment]
    critic_feedback: list[str]
    approved: bool
    revision_count: int
    report: str


AgentNode = Callable[[WorkflowState], dict[str, object]]


class KnowledgeCollection(Protocol):
    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, str]],
    ) -> object: ...

    def query(
        self,
        *,
        query_texts: list[str],
        n_results: int,
        where: dict[str, dict[str, list[str]]],
        include: list[str],
    ) -> dict[str, object]: ...


def get_knowledge_collection():
    """Return a persistent Chroma collection using its local default embeddings."""
    db_path = Path(
        os.environ.get(
            "CHROMA_DB_DIR", str(Path(__file__).with_name("chroma_db"))
        )
    )
    client = chromadb.PersistentClient(path=str(db_path))
    return client.get_or_create_collection(name=KNOWLEDGE_COLLECTION)


def researcher_agent(
    state: WorkflowState,
    *,
    collection: KnowledgeCollection | None = None,
) -> dict[str, object]:
    """Embed mock knowledge in Chroma and retrieve evidence relevant to the question."""
    knowledge = state.get("mock_knowledge", [])
    if not knowledge:
        raise ValueError("mock_knowledge must contain at least one item")
    question = state.get("question", "").strip()
    if not question:
        raise ValueError("The researcher requires a client question")

    evidence: list[Evidence] = []
    source_ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str]] = []
    for index, item in enumerate(knowledge, start=1):
        required_fields = ("risk_area", "mock_observation", "validation_needed")
        if any(not item.get(field, "").strip() for field in required_fields):
            raise ValueError(f"Mock knowledge item {index} is missing required fields")
        source_id = f"mock_knowledge_{index:02}"
        source_ids.append(source_id)
        documents.append(
            "\n".join(
                (
                    f"Risk area: {item['risk_area']}",
                    f"Mock observation: {item['mock_observation']}",
                    f"Validation needed: {item['validation_needed']}",
                )
            )
        )
        metadatas.append(
            {
                "source_id": source_id,
                "risk_area": item["risk_area"],
                "mock_observation": item["mock_observation"],
                "validation_needed": item["validation_needed"],
            }
        )

    active_collection = (
        collection if collection is not None else get_knowledge_collection()
    )
    active_collection.upsert(
        ids=source_ids,
        documents=documents,
        metadatas=metadatas,
    )
    results = active_collection.query(
        query_texts=[question],
        n_results=min(len(source_ids), RETRIEVAL_TOP_K),
        where={"source_id": {"$in": source_ids}},
        include=["metadatas"],
    )
    result_metadatas = results.get("metadatas")
    if not isinstance(result_metadatas, list) or not result_metadatas:
        raise RuntimeError("Chroma returned no metadata for the research query")
    retrieved = result_metadatas[0]
    if not isinstance(retrieved, list) or not retrieved:
        raise RuntimeError("Chroma returned no matching mock research evidence")

    for metadata in retrieved:
        if not isinstance(metadata, dict):
            raise RuntimeError("Chroma returned malformed evidence metadata")
        try:
            values = {
                field: metadata[field]
                for field in (
                    "source_id",
                    "risk_area",
                    "mock_observation",
                    "validation_needed",
                )
            }
            if any(
                not isinstance(value, str) or not value.strip()
                for value in values.values()
            ):
                raise RuntimeError("Chroma returned incomplete evidence metadata")
            evidence.append(
                {
                    "source_id": values["source_id"],
                    "risk_area": values["risk_area"],
                    "mock_observation": values["mock_observation"],
                    "validation_needed": values["validation_needed"],
                }
            )
        except KeyError as exc:
            raise RuntimeError(
                f"Chroma evidence is missing required metadata: {exc.args[0]}"
            ) from exc

    return {"evidence": evidence}


def _create_groq_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is required. Add it to .env or export it in your shell."
        )
    return Groq(api_key=api_key)


def analyst_agent(
    state: WorkflowState,
    *,
    client: Groq | None = None,
) -> dict[str, object]:
    """Use Groq to create an evidence-grounded analysis, including critic feedback."""
    evidence = state.get("evidence", [])
    if not evidence:
        raise ValueError("The analyst requires researcher evidence")

    groq_client = client if client is not None else _create_groq_client()
    prompt = {
        "client_question": state.get("question", ""),
        "research_evidence": evidence,
        "critic_feedback_to_address": state.get("critic_feedback", []),
        "output_requirements": {
            "format": "JSON object with one key named analysis",
            "analysis_item_fields": [
                "risk_area",
                "source_id",
                "priority",
                "rationale",
                "mitigation",
                "owner",
                "validation",
            ],
            "instructions": (
                "Use only the supplied evidence; do not invent facts or source IDs. "
                "Prioritize risks and give actionable mitigations. Address every "
                "critic feedback item on revisions."
            ),
        },
    }
    response = groq_client.chat.completions.create(
        model=os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL),
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a semiconductor supply-chain risk analyst. "
                    "Return valid JSON only, following the requested structure. "
                    "Treat mock observations as unverified hypotheses."
                ),
            },
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Groq returned an empty analysis")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Groq returned invalid JSON for the analysis") from exc

    assessments = parsed.get("analysis") if isinstance(parsed, dict) else None
    if not isinstance(assessments, list):
        raise ValueError("Groq analysis JSON must contain an 'analysis' list")
    required_fields = (
        "risk_area",
        "source_id",
        "priority",
        "rationale",
        "mitigation",
        "owner",
        "validation",
    )
    typed_assessments: list[RiskAssessment] = []
    for index, assessment in enumerate(assessments, start=1):
        if not isinstance(assessment, dict) or any(
            not isinstance(assessment.get(field), str)
            or not assessment[field].strip()
            for field in required_fields
        ):
            raise ValueError(
                f"Groq analysis item {index} is missing required string fields"
            )
        typed_assessments.append(
            {
                "risk_area": assessment["risk_area"],
                "source_id": assessment["source_id"],
                "priority": assessment["priority"],
                "rationale": assessment["rationale"],
                "mitigation": assessment["mitigation"],
                "owner": assessment["owner"],
                "validation": assessment["validation"],
            }
        )

    revisions = state.get("revision_count", 0)
    if state.get("analysis"):
        revisions += 1
    return {"analysis": typed_assessments, "revision_count": revisions}


def critic_agent(state: WorkflowState) -> dict[str, object]:
    """Approve complete, evidence-linked plans or return actionable feedback."""
    evidence = state.get("evidence", [])
    analysis = state.get("analysis", [])
    evidence_ids = {item["source_id"] for item in evidence}
    feedback: list[str] = []

    if not analysis:
        feedback.append("Add a risk assessment grounded in the researcher evidence.")
    for index, item in enumerate(analysis, start=1):
        if item.get("source_id") not in evidence_ids:
            feedback.append(f"Assessment {index} must cite a researcher evidence ID.")
        for field, label in (
            ("priority", "a priority"),
            ("rationale", "an evidence-based rationale"),
            ("mitigation", "a specific mitigation"),
            ("owner", "an accountable owner"),
            ("validation", "a validation step"),
        ):
            if not item.get(field, "").strip():
                feedback.append(f"Assessment {index} needs {label}.")

    approved = not feedback
    return {"approved": approved, "critic_feedback": feedback}


def report_agent(state: WorkflowState) -> dict[str, object]:
    """Produce a client-ready report only after the critic approves the analysis."""
    if not state.get("approved"):
        raise RuntimeError("The report agent cannot run before critic approval")

    question = state.get("question", "Semiconductor component sourcing expansion")
    analysis = state.get("analysis", [])
    lines = [
        "# Semiconductor Component Sourcing: Risk and Resilience Brief",
        "",
        f"## Client question\n{question}",
        "",
        "## Executive recommendation",
        (
            "Expand sourcing through a risk-tiered portfolio rather than relying "
            "on a single broad diversification target. Qualify alternates for "
            "critical parts, secure realistic capacity commitments, and link "
            "inventory decisions to recovery time and obsolescence exposure."
        ),
        "",
        "## Priority supplier risks and controls",
    ]
    for item in analysis:
        lines.extend(
            [
                f"### {item['priority']} — {item['risk_area']}",
                f"- **Assessment:** {item['rationale']}",
                f"- **Mitigation:** {item['mitigation']}",
                f"- **Owner:** {item['owner']}",
                f"- **Validate:** {item['validation']}",
                f"- **Evidence:** `{item['source_id']}` (mock input)",
            ]
        )
    lines.extend(
        [
            "",
            "## Recommended execution sequence",
            "1. Segment components by business criticality, substitutability, and recovery time.",
            "2. Map supplier manufacturing sites and critical sub-tier dependencies.",
            "3. Prioritize alternate qualification and capacity agreements for high-risk parts.",
            "4. Set lifecycle, quality, traceability, and trade-compliance review controls.",
            "5. Monitor supplier performance and refresh demand, inventory, and disruption scenarios.",
            "",
            "## Evidence limitation",
            (
                "This prototype uses supplied mock knowledge only. Risk statements "
                "are hypotheses for investigation, not verified market intelligence. "
                "Validate supplier-specific facts, current regulations, lead times, "
                "and commercial terms before making sourcing decisions."
            ),
        ]
    )
    return {"report": "\n".join(lines)}


def route_after_critic(
    state: WorkflowState,
) -> Literal["report", "analyst", "end"]:
    if state.get("approved"):
        return "report"
    if state.get("revision_count", 0) < MAX_REVISIONS:
        return "analyst"
    return "end"


def build_workflow(
    *,
    researcher: AgentNode = researcher_agent,
    analyst: AgentNode = analyst_agent,
    critic: AgentNode = critic_agent,
    report: AgentNode = report_agent,
):
    """Build the four-agent graph; node injection supports focused workflow tests."""
    graph = StateGraph(WorkflowState)
    graph.add_node("researcher", researcher)
    graph.add_node("analyst", analyst)
    graph.add_node("critic", critic)
    graph.add_node("report", report)
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_edge("analyst", "critic")
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {"report": "report", "analyst": "analyst", "end": END},
    )
    graph.add_edge("report", END)
    return graph.compile()


def run_mock_workflow(
    *,
    researcher: AgentNode = researcher_agent,
    analyst: AgentNode = analyst_agent,
) -> WorkflowState:
    return build_workflow(researcher=researcher, analyst=analyst).invoke(
        {
            "question": (
                "What are the major supplier risks when expanding semiconductor "
                "component sourcing, and how should disruptions be reduced?"
            ),
            "mock_knowledge": MOCK_KNOWLEDGE,
        }
    )


if __name__ == "__main__":
    final_state = run_mock_workflow()
    if final_state.get("approved"):
        print(final_state["report"])
    else:
        feedback = "\n".join(final_state.get("critic_feedback", []))
        raise SystemExit(f"Analysis was not approved after revisions:\n{feedback}")
