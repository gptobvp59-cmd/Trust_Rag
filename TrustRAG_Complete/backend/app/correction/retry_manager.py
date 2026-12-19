class RetryManager:
    def __init__(self, max_correction_iterations: int = 2, max_retrieval_attempts: int = 3):
        self.max_correction_iterations = max_correction_iterations
        self.max_retrieval_attempts = max_retrieval_attempts
        self.retrieval_attempts = 1

    def can_retrieve_again(self) -> bool:
        return self.retrieval_attempts < self.max_retrieval_attempts

    def record_retrieval(self) -> None:
        self.retrieval_attempts += 1
