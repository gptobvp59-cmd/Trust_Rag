class TrustRAGError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class DocumentProcessingError(TrustRAGError):
    pass


class ProviderUnavailableError(TrustRAGError):
    def __init__(self, message: str):
        super().__init__(message, status_code=503)


class VerificationError(TrustRAGError):
    pass
