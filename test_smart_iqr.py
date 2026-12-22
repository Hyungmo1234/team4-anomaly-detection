import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from smart_iqr import SmartIQR
from SMART_deviation import collect


class SmartIQRTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(dict(
            date="2026-04-01", model="demo", serial_number=range(100), smart_5_raw=0
        ))

    def test_zero_iqr_and_unseen_model(self):
        detector = SmartIQR("Demo").fit(self.data)
        batch = self.data.iloc[:3].copy()
        batch.loc[1, "smart_5_raw"] = 1
        batch.loc[2, "model"] = "unseen"
        result, detail = detector.predict(batch)
        self.assertEqual(result["표시"].tolist(), ["범위 내", "재할당 섹터 수 이탈", "판단 보류"])
        self.assertEqual(detail["이탈량"].tolist(), [1])

    def test_boundary_and_missing(self):
        detector = SmartIQR.load(Path(__file__).with_name("Seagate.json"))
        batch = self.data.iloc[:3].copy()
        batch["model"] = "ST8000NM0055"
        batch["smart_5_raw"] = [20, 21, None]
        result, detail = detector.predict(batch)
        self.assertEqual(result["표시"].tolist(), ["범위 내", "재할당 섹터 수 이탈", "판단 보류"])
        self.assertEqual(detail["이탈량"].tolist(), [1])

    def test_csv_and_round_trip(self):
        with TemporaryDirectory() as tmp:
            ref, test, saved = [Path(tmp) / f for f in ["ref.csv", "day.csv", "model.json"]]
            self.data.to_csv(ref, index=False)
            self.data.assign(date="2026-07-01").to_csv(test, index=False)
            sample, day, end = collect([ref], [test])
            self.assertEqual(len(sample), 100)
            self.assertGreater(day.date.min(), end)
            SmartIQR("Demo").fit(self.data).save(saved)
            self.assertTrue(SmartIQR.load(saved).predict(day)[1].empty)


if __name__ == "__main__":
    unittest.main()
