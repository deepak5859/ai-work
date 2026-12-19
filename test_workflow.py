import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from workflow import (
    MOCK_KNOWLEDGE,
    analyst_agent,
    build_workflow,
    critic_agent,
    researcher_agent,
    run_mock_workflow,
)


class FakeCollection:
    def __init__(self):
        self.records = {}
        self.query_args = None

    def upsert(self, *, ids, documents, metadatas):
        for source_id, document, metadata in zip(ids, documents, metadatas):
            self.records[source_id] = {"document": document, "metadata": metadata}

    def query(self, *, query_texts, n_results, where, include):
        self.query_args = {
            "query_texts": query_texts,
            "n_results": n_results,
            "where": where,
            "include": include,
        }
        source_ids = where["source_id"]["$in"]
        metadatas = [
            self.records[source_id]["metadata"]
            for source_id in source_ids[:n_results]
            if source_id in self.records
        ]
        return {"metadatas": [metadatas]}


class FakeGroqClient:
    def __init__(self, content):
        self.content = content
        self.request = None
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create_completion)
        )

    def create_completion(self, **kwargs):
        self.request = kwargs
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def valid_assessments(evidence):
    return [
        {
            "risk_area": item["risk_area"],
            "source_id": item["source_id"],
            "priority": "High",
            "rationale": item["mock_observation"],
            "mitigation": "Qualify an alternate and review supplier capacity.",
            "owner": "Supply-chain lead",
            "validation": item["validation_needed"],
        }
        for item in evidence
    ]


def fake_analyst(state):
    response = FakeGroqClient(
        json.dumps({"analysis": valid_assessments(state["evidence"])})
    )
    return analyst_agent(state, client=response)


class WorkflowTests(unittest.TestCase):
    def test_researcher_indexes_and_retrieves_traceable_evidence(self):
        collection = FakeCollection()
        question = "Which supplier risks could disrupt semiconductor sourcing?"

        result = researcher_agent(
            {"question": question, "mock_knowledge": MOCK_KNOWLEDGE},
            collection=collection,
        )

        self.assertEqual(len(collection.records), len(MOCK_KNOWLEDGE))
        self.assertEqual(collection.query_args["query_texts"], [question])
        self.assertEqual(
            result["evidence"][0]["source_id"], "mock_knowledge_01"
        )
        self.assertEqual(
            result["evidence"][0]["risk_area"], MOCK_KNOWLEDGE[0]["risk_area"]
        )

    def test_groq_analyst_passes_research_and_critic_feedback(self):
        evidence = [
            {
                "source_id": "mock_knowledge_01",
                "risk_area": "Concentration",
                "mock_observation": "Possible dependency.",
                "validation_needed": "Map suppliers.",
            }
        ]
        client = FakeGroqClient(json.dumps({"analysis": valid_assessments(evidence)}))

        result = analyst_agent(
            {
                "question": "How can disruption be reduced?",
                "evidence": evidence,
                "critic_feedback": ["Add an accountable owner."],
            },
            client=client,
        )

        self.assertEqual(result["analysis"][0]["source_id"], "mock_knowledge_01")
        self.assertEqual(
            client.request["model"], "llama-3.3-70b-versatile"
        )
        prompt = client.request["messages"][1]["content"]
        self.assertIn("Add an accountable owner.", prompt)
        self.assertEqual(client.request["response_format"], {"type": "json_object"})

    def test_analyst_rejects_invalid_groq_json(self):
        client = FakeGroqClient("not JSON")

        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            analyst_agent(
                {
                    "evidence": [
                        {
                            "source_id": "mock_knowledge_01",
                            "risk_area": "Concentration",
                            "mock_observation": "Possible dependency.",
                            "validation_needed": "Map suppliers.",
                        }
                    ]
                },
                client=client,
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
        collection = FakeCollection()
        calls = 0

        def first_draft_analyst(state):
            nonlocal calls
            calls += 1
            if state.get("critic_feedback"):
                return fake_analyst(state)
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

        app = build_workflow(
            researcher=lambda state: researcher_agent(state, collection=collection),
            analyst=first_draft_analyst,
        )
        result = app.invoke(
            {
                "question": "How can supply disruption be reduced?",
                "mock_knowledge": MOCK_KNOWLEDGE[:1],
            }
        )

        self.assertTrue(result["approved"])
        self.assertEqual(result["revision_count"], 1)
        self.assertEqual(calls, 2)
        self.assertIn("## Priority supplier risks and controls", result["report"])

    def test_workflow_stops_without_a_report_after_revision_limit(self):
        collection = FakeCollection()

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

        result = build_workflow(
            researcher=lambda state: researcher_agent(state, collection=collection),
            analyst=persistently_incomplete_analyst,
        ).invoke(
            {
                "question": "How can supply disruption be reduced?",
                "mock_knowledge": MOCK_KNOWLEDGE[:1],
            }
        )

        self.assertFalse(result["approved"])
        self.assertEqual(result["revision_count"], 2)
        self.assertNotIn("report", result)

    def test_mock_workflow_produces_an_approved_report_with_integrations_injected(self):
        collection = FakeCollection()
        result = run_mock_workflow(
            researcher=lambda state: researcher_agent(state, collection=collection),
            analyst=fake_analyst,
        )

        self.assertTrue(result["approved"])
        self.assertEqual(len(result["evidence"]), len(MOCK_KNOWLEDGE))
        self.assertIn("Evidence limitation", result["report"])
        self.assertNotIn("https://", result["report"])

    def test_missing_groq_key_is_reported(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY is required"):
                analyst_agent(
                    {
                        "evidence": [
                            {
                                "source_id": "mock_knowledge_01",
                                "risk_area": "Concentration",
                                "mock_observation": "Possible dependency.",
                                "validation_needed": "Map suppliers.",
                            }
                        ]
                    }
                )


if __name__ == "__main__":
    unittest.main()
