from deepeval.test_case import LLMTestCase
from deepeval.evaluate import evaluate
from deepeval.metrics import TaskCompletionMetric

from agent_instrumented import llm, support_agent

order = "Where is my order ORD-1042?"
output = support_agent(order)

test_case = LLMTestCase(
    input=order,
    actual_output=output,
)
task_completion_metric = TaskCompletionMetric(
    threshold=0.7,
    model="gpt-4o",
)

agent_model = llm.model
judge_model = task_completion_metric.evaluation_model or "unknown"

evaluate(
    test_cases=[test_case],
    metrics=[task_completion_metric],
    # Shown in Confident AI's "Group by · Identifier" view.
    identifier=f"judge={judge_model}",
    # Shown on the test run page; runs can be filtered and compared by these.
    hyperparameters={
        "agent model": agent_model,
        "judge model": judge_model,
    },
)  # type: ignore
