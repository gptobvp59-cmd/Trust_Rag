from pydantic import BaseModel


class EvaluationRunRequest(BaseModel):
    name: str = "TrustRAG Experiment"
    dataset_name: str = "synthetic_trustrag_sanity"
    mode: str = "compare"
    sample_size: int = 4
    top_k: int = 5
    max_iterations: int = 2
    num_runs: int = 1


class EvaluationMetricOut(BaseModel):
    system_variant: str
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg: float
    answer_faithfulness: float
    claim_support_rate: float
    unsupported_claim_rate: float
    contradiction_rate: float
    answer_relevance: float
    abstention_rate: float
    correction_success_rate: float
    avg_response_time_ms: float
    is_ground_truth_based: bool
    num_runs: int = 1
    ci_95_faithfulness: float = 0.0
    ci_95_support_rate: float = 0.0
