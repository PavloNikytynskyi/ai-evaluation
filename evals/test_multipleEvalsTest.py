import os
import sys

from deepeval.evaluate import AsyncConfig
sys.path.insert( 0, os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) ) )

from deepeval.contextvars import get_current_golden
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import PromptAlignmentMetric, StepEfficiencyMetric, AnswerRelevancyMetric
from deepeval.tracing import observe, update_current_trace
from agent_instrumented import support_agent


@observe(name="support_agent")
def support_agent_observe(user_input: str) -> str:
    return support_agent( user_input )

answer_relevancy = AnswerRelevancyMetric(threshold = 0.7, model = "gpt-4o") # Measures how relevant the actual_output is to the input
step_efficiency = StepEfficiencyMetric(threshold=0.5,model = "gpt-4o") # Measures how efficiently an AI agent completed its task
prompt_alignment = PromptAlignmentMetric(
    prompt_instructions=[
        "You are a friendly customer-support agent. "
        "Keep replies short and helpful."
    ], threshold= 0.7, model = "gpt-4o"
)


dataset = EvaluationDataset(goldens = [
    Golden(input = "Where is my order ORD-1042?", multimodal = False),
    Golden( input="What's the refund policy for electronics?", multimodal = False),
    Golden( input="I want to return order ORD-2099, what should I do?", multimodal = False),
])

for golden in dataset.evals_iterator(metrics = [prompt_alignment,step_efficiency,answer_relevancy], async_config=AsyncConfig(run_async=False)):
    support_agent_observe(golden.input)
