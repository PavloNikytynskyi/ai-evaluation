from deepeval.dataset import Golden, EvaluationDataset
from deepeval.metrics import TaskCompletionMetric, ToolCorrectnessMetric
from deepeval.tracing import observe, update_current_trace
from deepeval.contextvars import get_current_golden
from deepeval.test_case import ToolCall
from deepeval.evaluate import AsyncConfig

from agent_instrumented import support_agent


@observe(name="support_agent")
def support_agent_with_tracing(user_input: str) -> str:
    """Run the agent on a user message and return the final reply."""
    golden = get_current_golden()

    if golden:
        if golden.expected_tools:
        # Add the expected tools to the current trace for evaluation.
            update_current_trace(expected_tools=golden.expected_tools)
        if golden.expected_output:
            update_current_trace(expected_output=golden.expected_output)

    return support_agent(user_input)

# Create dataset
dataset = EvaluationDataset(
    goldens=[
        Golden(
            input="Where is my order ORD-1042?", 
            expected_tools=[ToolCall(name="get_order_status", input_parameters=None)],
            multimodal=False,
        ),
        Golden(
            input="What is the refund policy for electronics?", 
            expected_tools=[ToolCall(name="get_refund_policy", input_parameters=None)],
            multimodal=False,
        ),])

# Initialize metric
task_completion = TaskCompletionMetric(threshold=0.7, model="gpt-4o")
tool_correctness = ToolCorrectnessMetric(threshold=0.7, model="gpt-4o")

# Loop through dataset
# run_async=False: support_agent() starts its own event loop with asyncio.run(),
# which clashes with the loop DeepEval keeps running in async mode.
for golden in dataset.evals_iterator(
    metrics=[task_completion, tool_correctness],
    async_config=AsyncConfig(run_async=False),
):
    support_agent_with_tracing(golden.input)