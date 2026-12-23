from deepeval.test_case import LLMTestCase
from deepeval.evaluate import evaluate
from deepeval.metrics import TaskCompletionMetric

from agent_instrumented import support_agent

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
evaluate(test_cases = [test_case], metrics = [task_completion_metric]) # type: ignore