import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


IMPORTED_DATASETS_DIR = Path("datasets/evaluation/imported")


def _extract_items_and_meta(raw_data: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if isinstance(raw_data, dict):
        records = raw_data.get("records")
        if not isinstance(records, list):
            records = raw_data.get("data") if isinstance(raw_data.get("data"), list) else []
        meta = raw_data.get("metadata") if isinstance(raw_data.get("metadata"), dict) else {}
        return records, meta
    if isinstance(raw_data, list):
        return raw_data, {}
    raise ValueError("Dataset payload must be a JSON array, JSONL lines, or an object with 'records'.")


def _parse_text_payload(raw_text: str) -> Any:
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("Dataset payload is empty.")
    if stripped.startswith("[") or stripped.startswith("{"):
        return json.loads(stripped)
    lines = [json.loads(line) for line in stripped.splitlines() if line.strip()]
    return lines


def _safe_dataset_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return slug[:64] or "official_dataset"


def validate_official_dataset(
    raw_payload: Any,
    dataset_type: str = "hotpotqa",
    dataset_name: Optional[str] = None,
    dataset_version: Optional[str] = None,
    dataset_license: Optional[str] = None,
    dataset_split: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate an uploaded official benchmark (HotpotQA, FEVER, RAGTruth, or Custom GT).

    Preserves provenance metadata, record IDs, and ground-truth document/passage identifiers
    without fabricating missing relevance labels.
    """
    errors: List[str] = []
    warnings: List[str] = []

    try:
        parsed = _parse_text_payload(raw_payload) if isinstance(raw_payload, str) else raw_payload
        items, embedded_meta = _extract_items_and_meta(parsed)
    except Exception as exc:
        return {
            "valid": False,
            "errors": [f"Invalid JSON/JSONL dataset payload: {exc}"],
            "warnings": [],
            "metadata": {},
            "normalizedRecords": [],
            "recordCount": 0,
            "groundTruthCoverage": 0.0,
        }

    if not items:
        return {
            "valid": False,
            "errors": ["Dataset contains zero records."],
            "warnings": [],
            "metadata": {},
            "normalizedRecords": [],
            "recordCount": 0,
            "groundTruthCoverage": 0.0,
        }

    ds_type = (dataset_type or "custom_gt").strip().lower()
    if ds_type not in {"hotpotqa", "fever", "ragtruth", "custom_gt"}:
        errors.append(f"Unsupported official dataset_type '{dataset_type}'. Use hotpotqa, fever, ragtruth, or custom_gt.")

    meta = {
        "dataset_name": dataset_name or embedded_meta.get("dataset_name") or f"official_{ds_type}",
        "dataset_source": embedded_meta.get("dataset_source") or ("custom_user_supplied" if ds_type == "custom_gt" else "user_supplied"),
        "dataset_version": dataset_version or embedded_meta.get("dataset_version") or "unknown",
        "dataset_license": dataset_license or embedded_meta.get("dataset_license") or "unspecified",
        "dataset_split": dataset_split or embedded_meta.get("dataset_split") or "dev",
        "is_official": ds_type in {"hotpotqa", "fever", "ragtruth"} and bool(embedded_meta.get("source_url") and embedded_meta.get("dataset_source")),
    }
    if meta["dataset_version"] == "unknown":
        warnings.append("Dataset version not specified; provenance tracking recommends setting an explicit version.")
    if meta["dataset_license"] == "unspecified":
        warnings.append("Dataset license not specified; verify redistribution/benchmark license compliance.")
    if ds_type in {"hotpotqa", "fever", "ragtruth"} and not meta["is_official"]:
        warnings.append("Official benchmark provenance is unverified: provide source_url and dataset_source metadata before treating results as official.")

    normalized: List[Dict[str, Any]] = []
    gt_present_count = 0

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"Record {idx} is not a JSON object.")
            continue

        record_id = str(item.get("_id") or item.get("id") or "").strip()
        if not record_id:
            errors.append(f"Record {idx} is missing a required 'id' or '_id'.")
            continue

        rel_docs: List[str] = [str(x) for x in (item.get("relevant_doc_ids") or []) if str(x).strip()]
        rel_passages: List[str] = [str(x) for x in (item.get("relevant_passage_ids") or []) if str(x).strip()]
        question = ""
        reference_answer = ""
        supporting_context = ""
        label = str(item.get("label") or "SUPPORTED").strip()

        if ds_type == "hotpotqa":
            question = str(item.get("question") or "").strip()
            reference_answer = str(item.get("answer") or item.get("reference_answer") or "").strip()
            if not question:
                errors.append(f"HotpotQA record '{record_id}' missing 'question'.")
                continue
            supporting_facts = item.get("supporting_facts") or []
            if isinstance(supporting_facts, list):
                for fact in supporting_facts:
                    if isinstance(fact, (list, tuple)) and fact:
                        title = str(fact[0]).strip()
                        if title and title not in rel_docs:
                            rel_docs.append(title)
                        if len(fact) > 1 and title:
                            rel_passages.append(f"{title}#sent_{fact[1]}")
            ctx = item.get("context") or []
            if isinstance(ctx, list):
                supporting_context = " ".join(
                    " ".join(sents) if isinstance(sents, list) else str(sents)
                    for entry in ctx
                    for sents in ([entry[1]] if isinstance(entry, (list, tuple)) and len(entry) > 1 else [entry])
                )
            else:
                supporting_context = str(item.get("supporting_context") or "")

        elif ds_type == "fever":
            question = str(item.get("claim") or item.get("question") or "").strip()
            label = str(item.get("label") or "").strip()
            if not question:
                errors.append(f"FEVER record '{record_id}' missing 'claim'.")
                continue
            if label not in {"SUPPORTS", "REFUTES", "NOT ENOUGH INFO", "SUPPORTED"}:
                errors.append(f"FEVER record '{record_id}' has invalid label '{label}'.")
                continue
            reference_answer = label
            ev = item.get("evidence") or []
            if isinstance(ev, list):
                for group in ev:
                    if isinstance(group, list):
                        for entry in group:
                            if isinstance(entry, (list, tuple)) and len(entry) >= 3 and entry[2]:
                                doc_title = str(entry[2]).strip()
                                if doc_title not in rel_docs:
                                    rel_docs.append(doc_title)
                                if len(entry) >= 4 and entry[3] is not None:
                                    rel_passages.append(f"{doc_title}#sent_{entry[3]}")
            supporting_context = str(item.get("supporting_context") or "")

        elif ds_type == "ragtruth":
            question = str(item.get("question") or item.get("prompt") or "").strip()
            reference_answer = str(item.get("reference_answer") or item.get("response") or "").strip()
            if not question:
                errors.append(f"RAGTruth record '{record_id}' missing 'question' or 'prompt'.")
                continue
            supporting_context = str(item.get("supporting_context") or item.get("contexts") or "")

        else:  # custom_gt
            question = str(item.get("question") or "").strip()
            reference_answer = str(item.get("reference_answer") or item.get("answer") or "").strip()
            supporting_context = str(item.get("supporting_context") or "")
            if not question:
                errors.append(f"Record '{record_id}' missing 'question'.")
                continue

        has_gt = bool(rel_docs or rel_passages)
        if has_gt:
            gt_present_count += 1

        normalized.append(
            {
                "id": record_id,
                "record_id": record_id,
                "question": question,
                "reference_answer": reference_answer,
                "supporting_context": supporting_context,
                "relevant_doc_ids": rel_docs,
                "relevant_passage_ids": rel_passages,
                "label": label,
                "dataset_source": meta["dataset_source"],
                "dataset_version": meta["dataset_version"],
                "dataset_license": meta["dataset_license"],
                "dataset_split": meta["dataset_split"],
                "is_official": bool(meta.get("is_official", False)),
            }
        )

    coverage = round(gt_present_count / max(1, len(normalized)), 4) if normalized else 0.0
    if normalized and gt_present_count == 0:
        warnings.append(
            "No relevant_doc_ids, relevant_passage_ids, or supporting_facts found; ground-truth retrieval metrics (Precision@K/Recall@K/MRR/nDCG) will remain marked non-ground-truth."
        )

    return {
        "valid": len(errors) == 0 and len(normalized) > 0,
        "errors": errors[:25],
        "warnings": warnings,
        "metadata": meta,
        "normalizedRecords": normalized,
        "recordCount": len(normalized),
        "groundTruthCoverage": coverage,
    }


def import_official_dataset(
    raw_payload: Any,
    dataset_type: str,
    dataset_name: str,
    dataset_version: str = "1.0",
    dataset_license: str = "unspecified",
    dataset_split: str = "dev",
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    report = validate_official_dataset(
        raw_payload,
        dataset_type=dataset_type,
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        dataset_license=dataset_license,
        dataset_split=dataset_split,
    )
    if not report["valid"]:
        raise ValueError("; ".join(report["errors"]) or "Official dataset validation failed.")

    target_dir = base_dir or IMPORTED_DATASETS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = _safe_dataset_slug(dataset_name)
    out_path = target_dir / f"{slug}.json"
    bundle = {
        "metadata": report["metadata"],
        "records": report["normalizedRecords"],
    }
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return {
        "datasetId": f"official_{slug}",
        "path": str(out_path),
        "metadata": report["metadata"],
        "recordCount": report["recordCount"],
        "groundTruthCoverage": report["groundTruthCoverage"],
        "warnings": report["warnings"],
    }


def list_imported_datasets(base_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    target_dir = base_dir or IMPORTED_DATASETS_DIR
    if not target_dir.exists():
        return []
    found: List[Dict[str, Any]] = []
    for file in sorted(target_dir.glob("*.json")):
        try:
            payload = json.loads(file.read_text(encoding="utf-8"))
            records, meta = _extract_items_and_meta(payload)
            found.append(
                {
                    "id": f"official_{file.stem}",
                    "name": meta.get("dataset_name", file.stem),
                    "description": f"Imported official benchmark ({meta.get('dataset_split', 'dev')} split).",
                    "licenseNote": meta.get("dataset_license", "See dataset provenance"),
                    "datasetSource": meta.get("dataset_source", "official_imported"),
                    "datasetVersion": meta.get("dataset_version", "1.0"),
                    "datasetSplit": meta.get("dataset_split", "dev"),
                    "isOfficial": bool(meta.get("is_official", False)),
                    "sampleCount": len(records),
                    "path": str(file),
                }
            )
        except Exception:
            continue
    return found


class DatasetAdapter:
    """Adapter for loading internal synthetic sanity fixtures and validated official benchmarks."""

    @staticmethod
    def _load_bundle(path: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        raw = Path(path).read_text(encoding="utf-8").strip()
        if not raw:
            return [], {}
        if raw.startswith("[") or raw.startswith("{"):
            parsed = json.loads(raw)
        else:
            parsed = [json.loads(line) for line in raw.splitlines() if line.strip()]
        return _extract_items_and_meta(parsed)

    @staticmethod
    def _attach_common_fields(item: Dict[str, Any], meta: Dict[str, Any], default_source: str) -> Dict[str, Any]:
        rel_docs = [str(x) for x in (item.get("relevant_doc_ids") or []) if str(x).strip()]
        rel_passages = [str(x) for x in (item.get("relevant_passage_ids") or []) if str(x).strip()]
        return {
            "id": str(item.get("_id") or item.get("id") or ""),
            "record_id": str(item.get("_id") or item.get("id") or ""),
            "relevant_doc_ids": rel_docs,
            "relevant_passage_ids": rel_passages,
            "dataset_source": item.get("dataset_source") or meta.get("dataset_source", default_source),
            "dataset_version": item.get("dataset_version") or meta.get("dataset_version", "1.0"),
            "dataset_license": item.get("dataset_license") or meta.get("dataset_license", "MIT"),
            "dataset_split": item.get("dataset_split") or meta.get("dataset_split", "sanity"),
            "is_official": bool(meta.get("is_official", item.get("is_official", False))),
        }

    @staticmethod
    def load_synthetic_sanity(path: str = "datasets/evaluation/synthetic_trustrag_sanity.json", limit: int = 10) -> List[Dict]:
        items, meta = DatasetAdapter._load_bundle(path)
        records = []
        for item in items[:limit]:
            common = DatasetAdapter._attach_common_fields(item, meta, "synthetic_sanity")
            records.append(
                {
                    **common,
                    "question": item["question"],
                    "reference_answer": item.get("reference_answer") or item.get("answer", ""),
                    "supporting_context": item.get("supporting_context", ""),
                    "label": item.get("label", "SUPPORTED"),
                }
            )
        return records

    @staticmethod
    def load_hotpotqa_sample(path: str, limit: int = 10) -> List[Dict]:
        items, meta = DatasetAdapter._load_bundle(path)
        records = []
        for item in items[:limit]:
            common = DatasetAdapter._attach_common_fields(item, meta, "synthetic_sanity")
            ctx = item.get("context", [])
            flat_ctx = (
                " ".join(
                    " ".join(sents) if isinstance(sents, list) else str(sents)
                    for _, sents in ctx
                )
                if isinstance(ctx, list) and ctx
                else str(item.get("supporting_context", ""))
            )
            records.append(
                {
                    **common,
                    "question": item["question"],
                    "reference_answer": item.get("answer") or item.get("reference_answer", ""),
                    "supporting_context": flat_ctx,
                    "label": item.get("label", "SUPPORTED"),
                }
            )
        return records

    @staticmethod
    def load_fever_sample(path: str, limit: int = 10) -> List[Dict]:
        items, meta = DatasetAdapter._load_bundle(path)
        records = []
        for item in items[:limit]:
            common = DatasetAdapter._attach_common_fields(item, meta, "synthetic_sanity")
            records.append(
                {
                    **common,
                    "question": item.get("claim") or item.get("question", ""),
                    "reference_answer": item.get("reference_answer") or item.get("label", ""),
                    "supporting_context": item.get("supporting_context", ""),
                    "label": item.get("label", "NOT ENOUGH INFO"),
                }
            )
        return records

    @staticmethod
    def load_ragtruth_sample(path: str, limit: int = 10) -> List[Dict]:
        items, meta = DatasetAdapter._load_bundle(path)
        records = []
        for item in items[:limit]:
            common = DatasetAdapter._attach_common_fields(item, meta, "synthetic_sanity")
            records.append(
                {
                    **common,
                    "question": item.get("question") or item.get("prompt", ""),
                    "reference_answer": item.get("reference_answer") or item.get("response", ""),
                    "supporting_context": item.get("supporting_context", ""),
                    "label": item.get("label", "SUPPORTED"),
                }
            )
        return records
