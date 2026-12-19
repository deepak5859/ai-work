"""LangGraph workflow for mock semiconductor supplier-risk analysis."""

from __future__ import annotations

from typing import Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


MAX_REVISIONS = 2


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


def researcher_agent(state: WorkflowState) -> dict[str, object]:
    """Turn supplied mock knowledge into traceable, explicitly unverified evidence."""
    knowledge = state.get("mock_knowledge", [])
    if not knowledge:
        raise ValueError("mock_knowledge must contain at least one item")

    evidence: list[Evidence] = []
    for index, item in enumerate(knowledge, start=1):
        required_fields = ("risk_area", "mock_observation", "validation_needed")
        if any(not item.get(field, "").strip() for field in required_fields):
            raise ValueError(f"Mock knowledge item {index} is missing required fields")
        evidence.append(
            {
                "source_id": f"mock_knowledge_{index:02}",
                "risk_area": item["risk_area"],
                "mock_observation": item["mock_observation"],
                "validation_needed": item["validation_needed"],
            }
        )

    return {"evidence": evidence}


def analyst_agent(state: WorkflowState) -> dict[str, object]:
    """Develop a prioritized mitigation plan, incorporating any critic feedback."""
    evidence = state.get("evidence", [])
    if not evidence:
        raise ValueError("The analyst requires researcher evidence")

    mitigation_by_risk = {
        "Geographic and sub-tier concentration": (
            "Qualify an independent source where feasible; map critical sub-tiers "
            "and test alternate-site recovery."
        ),
        "Capacity allocation and long lead times": (
            "Secure capacity commitments tied to rolling forecasts and maintain "
            "a scenario-based buffer for critical parts."
        ),
        "Lifecycle and qualification": (
            "Establish lifecycle monitoring, change-notification terms, and a "
            "prequalified alternate or redesign plan."
        ),
        "Geopolitical, trade, and regulatory exposure": (
            "Map origin and routes, monitor applicable restrictions, and prepare "
            "compliant alternate routes or sources."
        ),
        "Quality, authenticity, and traceability": (
            "Buy through authorized channels, require lot-level traceability, and "
            "risk-tier incoming inspection."
        ),
        "Demand and price volatility": (
            "Use demand scenarios, review take-or-pay and price-adjustment terms, "
            "and set inventory limits with finance."
        ),
    }
    assessments: list[RiskAssessment] = []
    for item in evidence:
        area = item["risk_area"]
        assessments.append(
            {
                "risk_area": area,
                "source_id": item["source_id"],
                "priority": (
                    "High"
                    if area
                    in {
                        "Geographic and sub-tier concentration",
                        "Capacity allocation and long lead times",
                        "Quality, authenticity, and traceability",
                    }
                    else "Medium"
                ),
                "rationale": item["mock_observation"],
                "mitigation": mitigation_by_risk.get(
                    area,
                    "Assess exposure, identify a named mitigation owner, and qualify "
                    "a fallback before increasing dependency.",
                ),
                "owner": "Supply-chain lead, with quality/procurement as applicable",
                "validation": item["validation_needed"],
            }
        )

    revisions = state.get("revision_count", 0)
    if state.get("analysis"):
        revisions += 1
    return {"analysis": assessments, "revision_count": revisions}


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


def run_mock_workflow() -> WorkflowState:
    return build_workflow().invoke(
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
