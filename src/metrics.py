"""
Prometheus metrics for the transpiler service.
"""
from prometheus_client import Counter, Histogram

transpile_total = Counter(
    "transpile_total",
    "Total number of transpile requests",
    ["intent", "language", "used_llm"],
)

transpile_latency = Histogram(
    "transpile_latency_ms",
    "Transpile request latency in milliseconds",
    buckets=[10, 25, 50, 100, 250, 500, 1000, 2500, 5000],
)

transpile_llm_failures = Counter(
    "transpile_llm_failures_total",
    "Number of LLM calls that failed and fell back to rule-based",
)
