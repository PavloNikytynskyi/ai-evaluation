import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    BaseMetric,
    PromptAlignmentMetric,
    StepEfficiencyMetric,
)
from deepeval.test_case import LLMTestCase
from deepeval.tracing import observe

from agent_instrumented import support_agent


@observe(name="support_agent")
def support_agent_observe(user_input: str) -> str:
    return support_agent(user_input)


class MaxSentencesMetric(BaseMetric):
    """Deterministic check: the reply has at most `max_sentences` sentences.

    Counting is a job for code, not an LLM judge: GPT-4o counted 2-3 sentence
    replies as "4 sentences". This metric gives the same answer every run and
    costs nothing.
    """

    _SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")

    def __init__(self, max_sentences: int = 3):
        self.max_sentences = max_sentences
        self.threshold = 1.0
        self.async_mode = False

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        reply = (test_case.actual_output or "").strip()
        count = len(self._SENTENCE_END.findall(reply)) or (1 if reply else 0)
        score = 1.0 if count <= self.max_sentences else 0.0
        self.score = score
        self.reason = f"{count} sentence(s); limit is {self.max_sentences}."
        self.success = score >= 1.0
        return score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self) -> str:  # pyright: ignore[reportIncompatibleMethodOverride]
        return "Max Sentences"


class NoClosingOfferMetric(BaseMetric):
    """Deterministic check: the reply doesn't end with a question or an offer
    of further help ("let me know...", "anything else?").

    Only the LAST sentence is checked, so a real next step such as
    "contact us with your order ID" still passes. The LLM judge failed that
    reply as "not requested"; a fixed phrase list can't drift like that.
    """

    _LAST_SENTENCE = re.compile(r"[^.!?]*[.!?]*\s*$")
    _TRAILING_SYMBOLS = re.compile(r"[^\w.!?]+$")
    _OFFER_PHRASES = re.compile(
        r"let me know|feel free|anything else|happy to help|glad to help"
        r"|(any|other|more|further) questions|can i help|i can help",
        re.IGNORECASE,
    )

    def __init__(self):
        self.threshold = 1.0
        self.async_mode = False

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        # Drop trailing emojis/symbols so "...help you with? 😊" still ends in "?".
        reply = self._TRAILING_SYMBOLS.sub("", (test_case.actual_output or "").strip())
        last = self._LAST_SENTENCE.search(reply)
        last_sentence = last.group(0).strip() if last else reply
        offer = self._OFFER_PHRASES.search(last_sentence)
        if reply.endswith("?"):
            self.reason = f'Ends with a question: "{last_sentence}"'
        elif offer:
            self.reason = f'Closing offer "{offer.group(0)}" in: "{last_sentence}"'
        else:
            self.reason = "No closing offer or question."
        score = 0.0 if reply.endswith("?") or offer else 1.0
        self.score = score
        self.success = score >= 1.0
        return score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self) -> str:  # pyright: ignore[reportIncompatibleMethodOverride]
        return "No Closing Offer"


# Measures how relevant the actual_output is to the input
answer_relevancy = AnswerRelevancyMetric(threshold=0.7, model="gpt-4o")
# Measures how efficiently an AI agent completed its task
step_efficiency = StepEfficiencyMetric(threshold=0.5, model="gpt-4o")
prompt_alignment = PromptAlignmentMetric(
    # One list item per instruction: the score is the share of items followed.
    # (Adjacent strings without a comma are joined into ONE item by Python.)
    # Only qualitative instructions the judge can check from the reply text:
    # - "used the tools" -> ToolCorrectnessMetric (the judge never sees the trace)
    # - "at most 3 sentences" -> MaxSentencesMetric (LLM judges miscount)
    # - "no closing offer"    -> NoClosingOfferMetric (the judge over-applied it)
    prompt_instructions=[
        "Be friendly and polite.",
    ],
    threshold=0.7,
    model="gpt-4o",
)
max_sentences = MaxSentencesMetric(max_sentences=3)
no_closing_offer = NoClosingOfferMetric()


dataset = EvaluationDataset(goldens=[
    Golden(input="Where is my order ORD-1042?", multimodal=False),
    Golden(input="What's the refund policy for electronics?", multimodal=False),
    Golden(input="I want to return order ORD-2099, what should I do?", multimodal=False),
])

# run_async=False: support_agent() starts its own event loop with asyncio.run().
for golden in dataset.evals_iterator(
    metrics=[
        prompt_alignment,
        step_efficiency,
        answer_relevancy,
        max_sentences,
        no_closing_offer,
    ],
    async_config=AsyncConfig(run_async=False),
):
    support_agent_observe(golden.input)
