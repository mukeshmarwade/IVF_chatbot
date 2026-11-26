from prometheus_client import Counter, Histogram, Gauge

# Metrics
REQUEST_COUNT = Counter(
    "ivf_chatbot_requests_total",
    "Total number of chatbot queries"
)

REQUEST_LATENCY = Histogram(
  "ivf_chatbot_response_latency_seconds",
  "Response latency of IVF chatbot",
  buckets=(0.5,1,2,3,5,8,13)
)

ERROR_COUNT = Counter(
    "ivf_chatbot_errors_total",
    "Total chatbot errors"
)

INVALID_RETRIEVAL_COUNT = Counter(
    "ivf_chatbot_invalid_retrievals_total",
    "Number of queries where retrieval was attempted but not needed or unusable"
)

intent_counter = Counter(
    "ivf_chatbot_intent_total",
    "Total number of chatbot queries per intent",
    ["intent"]
)

confidence_gauge = Gauge(
    "ivf_chatbot_confidence_score",
    "Confidence score of chatbot responses",
    ["intent"]
)

