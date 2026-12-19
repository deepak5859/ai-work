import unittest

from workflow import (
    MOCK_KNOWLEDGE,
    analyst_agent,
    build_workflow,
    critic_agent,
    researcher_agent,
    run_mock_workflow,
)


class WorkflowTests(unittest.TestCase):
    def test_researcher_receives_mock_knowledge_and_returns_traceable_evidence(self):
        result = researcher_agent({"mock_knowledge": MOCK_KNOWLEDGE})

        self.assertEqual(len(result["evidence"]), len(MOCK_KNOWLEDGE))
        self.assertEqual(result["evidence"][0]["source_id"], "mock_knowledge_01")
        self.assertEqual(
            result["evidence"][0]["risk_area"], MOCK_KNOWLEDGE[0]["risk_area"]
        )

    def test_critic_rejects_incomplete_analysis_with_actionable_feedback(self):
        result = critic_agent(
            {
                "evidence": [
                    {
                        "source_id": "mock_knowledge_01",
                        "risk_area": "Concentration",
                        "mock_observation": "Possible dependency.",
                        "validation_needed": "Map suppliers.",
                    }
                ],
                "analysis": [
                    {
                        "risk_area": "Concentration",
                        "source_id": "mock_knowledge_01",
                        "priority": "",
                        "rationale": "Possible dependency.",
                        "mitigation": "",
                        "owner": "",
                        "validation": "Map suppliers.",
                    }
                ],
            }
        )

        self.assertFalse(result["approved"])
        self.assertTrue(any("priority" in note for note in result["critic_feedback"]))
        self.assertTrue(any("mitigation" in note for note in result["critic_feedback"]))

    def test_critic_feedback_returns_to_analyst_and_then_report(self):
        def first_draft_analyst(state):
            if state.get("critic_feedback"):
                return analyst_agent(state)
            return {
                "analysis": [
                    {
                        "risk_area": "Concentration",
                        "source_id": state["evidence"][0]["source_id"],
                        "priority": "",
                        "rationale": state["evidence"][0]["mock_observation"],
                        "mitigation": "",
                        "owner": "",
                        "validation": state["evidence"][0]["validation_needed"],
                    }
                ],
                "revision_count": 0,
            }

        app = build_workflow(analyst=first_draft_analyst)
        result = app.invoke(
            {
                "question": "How can supply disruption be reduced?",
                "mock_knowledge": MOCK_KNOWLEDGE[:1],
            }
        )

        self.assertTrue(result["approved"])
        self.assertEqual(result["revision_count"], 1)
        self.assertIn("## Priority supplier risks and controls", result["report"])

    def test_workflow_stops_without_a_report_after_revision_limit(self):
        def persistently_incomplete_analyst(state):
            return {
                "analysis": [
                    {
                        "risk_area": "Concentration",
                        "source_id": state["evidence"][0]["source_id"],
                        "priority": "",
                        "rationale": state["evidence"][0]["mock_observation"],
                        "mitigation": "",
                        "owner": "",
                        "validation": state["evidence"][0]["validation_needed"],
                    }
                ],
                "revision_count": state.get("revision_count", 0)
                + (1 if state.get("analysis") else 0),
            }

        result = build_workflow(analyst=persistently_incomplete_analyst).invoke(
            {
                "question": "How can supply disruption be reduced?",
                "mock_knowledge": MOCK_KNOWLEDGE[:1],
            }
        )

        self.assertFalse(result["approved"])
        self.assertEqual(result["revision_count"], 2)
        self.assertNotIn("report", result)

    def test_default_workflow_produces_an_approved_report(self):
        result = run_mock_workflow()

        self.assertTrue(result["approved"])
        self.assertEqual(len(result["evidence"]), len(MOCK_KNOWLEDGE))
        self.assertIn("Evidence limitation", result["report"])
        self.assertNotIn("https://", result["report"])


if __name__ == "__main__":
    unittest.main()
