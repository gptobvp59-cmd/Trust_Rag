import tempfile
import unittest
from pathlib import Path
from datasets.adapters import (
    DatasetAdapter,
    import_official_dataset,
    list_imported_datasets,
    validate_official_dataset,
)


class TestDatasetAdaptersAndValidation(unittest.TestCase):
    def test_synthetic_fixtures_marked_non_official(self):
        for path, loader in (
            ("datasets/evaluation/synthetic_trustrag_sanity.json", DatasetAdapter.load_synthetic_sanity),
            ("datasets/evaluation/hotpotqa_sample.json", DatasetAdapter.load_hotpotqa_sample),
            ("datasets/evaluation/fever_sample.json", DatasetAdapter.load_fever_sample),
            ("datasets/evaluation/ragtruth_sample.json", DatasetAdapter.load_ragtruth_sample),
        ):
            records = loader(path, limit=10)
            self.assertGreater(len(records), 0)
            for rec in records:
                self.assertEqual(rec["dataset_source"], "synthetic_sanity")
                self.assertFalse(rec["is_official"])

    def test_validate_and_import_official_hotpotqa_and_fever(self):
        hp_payload = [
            {
                "_id": "5a8b57f25542995d1e6f1371",
                "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
                "answer": "yes",
                "supporting_facts": [["Scott Derrickson", 0], ["Ed Wood", 0]],
                "context": [["Scott Derrickson", ["Scott Derrickson is an American director."]]],
            }
        ]
        report = validate_official_dataset(
            {"metadata": {"dataset_source": "HotpotQA official release", "source_url": "https://hotpotqa.github.io/"},
             "records": hp_payload},
            dataset_type="hotpotqa",
            dataset_name="hotpotqa_dev_subset",
            dataset_version="2018-distractor",
            dataset_license="CC BY-SA 4.0",
            dataset_split="dev",
        )
        self.assertTrue(report["valid"])
        self.assertEqual(report["groundTruthCoverage"], 1.0)
        rec = report["normalizedRecords"][0]
        self.assertEqual(rec["record_id"], "5a8b57f25542995d1e6f1371")
        self.assertEqual(rec["relevant_doc_ids"], ["Scott Derrickson", "Ed Wood"])
        self.assertTrue(rec["is_official"])

        with tempfile.TemporaryDirectory() as tmp:
            imported = import_official_dataset(
                {"metadata": {"dataset_source": "HotpotQA official release", "source_url": "https://hotpotqa.github.io/"},
                 "records": hp_payload},
                dataset_type="hotpotqa",
                dataset_name="hotpotqa_dev_subset",
                dataset_version="2018-distractor",
                dataset_license="CC BY-SA 4.0",
                dataset_split="dev",
                base_dir=Path(tmp),
            )
            self.assertEqual(imported["recordCount"], 1)
            listed = list_imported_datasets(base_dir=Path(tmp))
            self.assertEqual(len(listed), 1)
            self.assertTrue(listed[0]["isOfficial"])

    def test_custom_ground_truth_is_never_marked_official(self):
        report = validate_official_dataset(
            [{"id": "custom-1", "question": "What is TrustRAG?", "answer": "A RAG framework."}],
            dataset_type="custom_gt",
            dataset_name="my_custom_questions",
        )
        self.assertTrue(report["valid"])
        self.assertFalse(report["metadata"]["is_official"])
        self.assertFalse(report["normalizedRecords"][0]["is_official"])

    def test_validate_rejects_malformed_records(self):
        bad_fever = [{"id": "1", "claim": "Earth orbits Sun", "label": "INVALID_LABEL"}]
        report = validate_official_dataset(bad_fever, dataset_type="fever")
        self.assertFalse(report["valid"])
        self.assertGreater(len(report["errors"]), 0)

        empty_report = validate_official_dataset([], dataset_type="hotpotqa")
        self.assertFalse(empty_report["valid"])


if __name__ == "__main__":
    unittest.main()
