"""Local integration test for the LangChain agent without a remote LLM."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from langchain_rag_agent import run_agent


class ToolCapableFakeModel(FakeMessagesListChatModel):
    """Let LangChain bind tools while returning deterministic test messages."""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


class LangChainRagAgentTest(unittest.TestCase):
    def test_agent_calls_real_retriever_and_returns_final_answer(self) -> None:
        model = ToolCapableFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_documents",
                            "args": {"query": "patient candidate genes"},
                            "id": "test-call-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Synthetic final answer based on retrieved evidence."),
            ]
        )
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            answer = run_agent("Which gene should be prioritized?", llm=model)

        output = stderr.getvalue()
        self.assertEqual(
            answer,
            "Synthetic final answer based on retrieved evidence.",
        )
        self.assertIn("[agent] Action: search_documents", output)
        self.assertIn("[retriever] Retrieved: patient_profile.txt", output)
        self.assertIn("[agent] Observation:", output)
        self.assertIn("[agent] Final Answer", output)


if __name__ == "__main__":
    unittest.main()
