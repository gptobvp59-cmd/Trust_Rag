from backend.app.verification.verification_report import VerificationReportData


def compute_claim_rates(report: VerificationReportData) -> dict:
    total = max(1, report.total_claims)
    return {
        "claim_support_rate": report.supported_count / total,
        "unsupported_claim_rate": report.unsupported_count / total,
        "contradiction_rate": report.contradicted_count / total,
    }
