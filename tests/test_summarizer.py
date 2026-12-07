import unittest

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from src.summarizer import summarize_documents


class FakeLanguageModel:
    def __init__(self):
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        return AIMessage(content=f"Summary {self.calls}")


class SequencedLanguageModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def invoke(self, _messages):
        response = self.responses[self.calls]
        self.calls += 1
        return AIMessage(content=response)


class CapturingLanguageModel:
    def __init__(self):
        self.messages = []

    def invoke(self, messages):
        self.messages.append(messages)
        return AIMessage(content="A concise summary")


class SummarizerTests(unittest.TestCase):
    def test_summarizes_chunks_and_reports_map_progress(self):
        llm = FakeLanguageModel()
        progress = []
        chunks = [
            Document(page_content="First section", metadata={"page": 1}),
            Document(page_content="Second section", metadata={"page": 2}),
        ]

        summary = summarize_documents(
            llm,
            chunks,
            progress_callback=lambda completed, total: progress.append((completed, total)),
        )

        self.assertEqual(summary, "Summary 3")
        self.assertEqual(progress, [(1, 2), (2, 2)])

    def test_applies_output_options_and_reports_api_calls(self):
        llm = CapturingLanguageModel()
        calls = []

        summarize_documents(
            llm,
            [Document(page_content="Important source text", metadata={"page": 1})],
            summary_style="Detailed",
            target_words=700,
            output_language="French",
            include_action_items=False,
            call_callback=calls.append,
        )

        self.assertEqual(calls, [1, 2])
        prompt_text = "\n".join(message.content for prompt in llm.messages for message in prompt)
        self.assertIn("Write in French", prompt_text)
        self.assertIn("700 words", prompt_text)
        self.assertIn("thorough summary", prompt_text)
        self.assertIn("Do not add an action items section", prompt_text)

    def test_rejects_empty_chunk_list(self):
        with self.assertRaisesRegex(ValueError, "no PDF text"):
            summarize_documents(FakeLanguageModel(), [])

    def test_reduces_multiple_times_until_one_chunk(self):
        long_note = "detail " * 800  # > 4000 chars, forces a reduce pass
        llm = SequencedLanguageModel(
            [long_note, long_note, "Condensed note", "Condensed note", "Final summary"]
        )
        chunks = [
            Document(page_content="First section", metadata={"page": 1}),
            Document(page_content="Second section", metadata={"page": 2}),
        ]

        summary = summarize_documents(llm, chunks)

        self.assertEqual(summary, "Final summary")
        self.assertEqual(llm.calls, 5)

    def test_raises_when_reduction_does_not_shrink(self):
        llm = SequencedLanguageModel(["detail " * 800] * 10)
        chunks = [
            Document(page_content="First", metadata={"page": 1}),
            Document(page_content="Second", metadata={"page": 2}),
        ]

        with self.assertRaisesRegex(RuntimeError, "could not be reduced"):
            summarize_documents(llm, chunks)

    def test_reads_structured_text_blocks(self):
        llm = SequencedLanguageModel(
            [
                [{"type": "text", "text": "From blocks"}],
                "From blocks final",
            ]
        )

        summary = summarize_documents(
            llm,
            [Document(page_content="Some text", metadata={"page": 1})],
        )
        self.assertEqual(summary, "From blocks final")

    def test_raises_on_empty_model_response(self):
        llm = SequencedLanguageModel([""])

        with self.assertRaisesRegex(RuntimeError, "empty or unsupported"):
            summarize_documents(
                llm,
                [Document(page_content="Some text", metadata={"page": 1})],
            )


if __name__ == "__main__":
    unittest.main()
