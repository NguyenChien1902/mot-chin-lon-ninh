"""Ensure the dashboard's resampled distribution matches the source CSV."""
import csv
import io
import json
import unittest
import zipfile
from collections import Counter
from pathlib import Path


class DashboardStatsTest(unittest.TestCase):
    def test_resampled_counts_match_training_data(self):
        app_dir = Path(__file__).resolve().parent
        with zipfile.ZipFile(app_dir.parent / "TraningDatasetHocMay-main.zip") as archive:
            rows = csv.DictReader(io.StringIO(archive.read(
                "TraningDatasetHocMay-main/data/processed/train_data_smotetomek.csv"
            ).decode("utf-8-sig")))
            expected = dict(Counter(row["Class"] for row in rows))
        stats = json.loads((app_dir / "models/dataset_stats.json").read_text(encoding="utf-8"))
        actual = stats["smote_tomek"]
        self.assertEqual(actual["class_distribution"], expected)
        self.assertEqual(actual["total_samples"], sum(expected.values()))
        self.assertEqual(set(expected), set(stats["class_distribution"]))
        self.assertEqual(stats["total_samples"], 13543)


if __name__ == "__main__":
    unittest.main()
