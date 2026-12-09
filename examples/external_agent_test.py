"""Standalone test script demonstrating an external Python AI agent integrating with AgentLens AI."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.external.sdk import AgentLensExternalClient  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Test an external agent sending telemetry to AgentLens AI")
    parser.add_argument("--base-url", default="http://127.0.0.1:8502", help="AgentLens Ingestion API URL")
    parser.add_argument("--agent-id", required=True, help="Registered External Agent ID")
    parser.add_argument("--api-key", required=True, help="External Agent Bearer Token")
    args = parser.parse_args()

    client = AgentLensExternalClient(
        base_url=args.base_url,
        agent_id=args.agent_id,
        api_key=args.api_key,
    )

    print("1. Testing authenticated connection...")
    ping_res = client.test_connection()
    print("   Ping result:", ping_res)

    print("2. Executing instrumented external agent with nested tool calls...")
    query = "Check order #ORD-4821 shipping status and summarize our 14-day return policy."
    docs = [
        "Orders ship within 24 hours; #ORD-4821 is currently In Transit via Express Courier.",
        "Customers may return unopened items within 14 calendar days for a full refund.",
    ]

    with client.trace_execution(
        input_text=query,
        model="external-custom-workflow-v1",
        retrieval_context=docs,
        expected_output="Order #ORD-4821 is In Transit via Express Courier, and unopened items qualify for a full refund within 14 calendar days.",
        tags=["external-test", "order-assistant"],
        metadata={"framework": "standalone-python", "env": "staging"},
        run_evaluation=True,
        eval_metrics=["Faithfulness", "Answer Relevancy", "Hallucination Safety", "Latency SLA"],
    ) as run:
        with run.step("order_orchestrator", span_type="agent", input_data={"query": query}) as root:
            with run.tool_call("fetch_order_status_api", input_data={"order_id": "ORD-4821"}) as t1:
                time.sleep(0.05)
                t1.output = {"status": "In Transit", "carrier": "Express Courier"}

            with run.step("policy_kb_lookup", span_type="retriever", input_data={"topic": "return policy"}) as r1:
                time.sleep(0.03)
                r1.output = {"chunks": len(docs)}

            with run.step("external_response_llm", span_type="generation", model="external-custom-workflow-v1") as g1:
                time.sleep(0.04)
                answer = (
                    "Order #ORD-4821 is currently In Transit via Express Courier. "
                    "Under our return policy, unopened items may be returned within 14 calendar days for a full refund."
                )
                g1.output = {"answer": answer}
                g1.prompt_tokens = 64
                g1.completion_tokens = 32

            root.output = {"completed": True}
            run.set_output(answer, prompt_tokens=64, completion_tokens=32)

    print("3. Ingestion Response:")
    print("  ", run.result)


if __name__ == "__main__":
    main()
