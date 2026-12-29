import logging
import re
import sys

SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
    re.compile(r"(AIza[0-9A-Za-z\-_]{16,})"),
    re.compile(r"(gsk_[0-9A-Za-z\-_]{12,})"),
    re.compile(r"(hf_[0-9A-Za-z]{12,})"),
    re.compile(r"((?:api_key|apikey|token|secret|password)\s*[=:]\s*['\"]?)([^'\"\s,;]{6,})", re.IGNORECASE),
]


def redact_secrets(message: str) -> str:
    sanitized = message
    for pattern in SECRET_PATTERNS:
        if pattern.groups >= 2:
            sanitized = pattern.sub(r"\1[REDACTED]", sanitized)
        elif pattern.groups == 1 and pattern.pattern.startswith("(Bearer"):
            sanitized = pattern.sub(r"\1[REDACTED]", sanitized)
        else:
            sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


class SecretRedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            redacted = redact_secrets(rendered)
            if redacted != rendered:
                record.msg = redacted
                record.args = ()
        except Exception:
            pass
        return True


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        handler.addFilter(SecretRedactingFilter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

