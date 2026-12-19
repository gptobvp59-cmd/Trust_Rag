from backend.app.verification.verification_report import VerificationReportData


class AbstentionHandler:
    @staticmethod
    def build_abstention_response(query: str, report: VerificationReportData) -> str:
        return (
            f"TrustRAG Abstained — Insufficient Verified Evidence.\n\n"
            f"Reliable evidence was insufficient to answer '{query}' without hallucination risk. "
            f"Verified {report.supported_count}/{report.total_claims} claims "
            f"({report.support_rate * 100:.1f}% support rate)."
        )
