from backend.app.verification.verification_report import VerificationReportData


def compute_faithfulness(report: VerificationReportData) -> float:
    return report.overall_faithfulness
