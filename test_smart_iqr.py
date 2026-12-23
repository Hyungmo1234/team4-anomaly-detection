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

    def test_only_available_core_metrics(self):
        for brand in ("WD", "Toshiba"):
            detector = SmartIQR(brand).fit(self.data.assign(smart_196_raw=0, smart_9_raw=0))
            batch = self.data.iloc[:1].assign(smart_196_raw=4, smart_5_raw=2, smart_9_raw=99)
            status, detail = detector.predict(batch)
            self.assertEqual(status["평가항목수"].tolist(), [2])
            self.assertEqual(status["표시"].iloc[0], "재할당 섹터 수 이탈 · 재할당 이벤트 수 이탈")
            self.assertEqual(detail["이탈량"].tolist(), [2, 4])
            missing = batch[["date","model","serial_number","smart_9_raw"]]
            self.assertEqual(detector.predict(missing)[0]["표시"].iloc[0], "판단 보류")
            self.assertTrue(SmartIQR(brand).fit(missing).predict(batch)[1].empty)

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

    def test_all_days_and_previous_quarter(self):
        data = pd.concat([
            self.data.assign(date=date, smart_5_raw=value, failure=failure)
            for date, value, failure in [
                ("2026-03-31", 900, 0), ("2026-04-01", 0, 0),
                ("2026-05-01", 8, 0), ("2026-06-01", 100, 1),
                ("2026-06-30", 500, 0), ("2026-07-01", 600, 0)]
        ])
        model = SmartIQR("Demo").fit(data, as_of="2026-07-01")
        self.assertEqual(model.bounds.iloc[0][["N","Q1","Q3","high"]].tolist(),
                         [100, 0, 8, 20])
        with TemporaryDirectory() as tmp:
            ref, test = Path(tmp)/"ref.csv", Path(tmp)/"day.csv"
            data.to_csv(ref, index=False)
            self.data.assign(date="2026-07-01").to_csv(test, index=False)
            from unittest.mock import patch
            with patch("SMART_deviation.CHUNK", 71):
                bounds, _, end = collect([ref], [test])
            pd.testing.assert_frame_equal(bounds, model.bounds)
            self.assertEqual(str(end.date()), model.end)

    def test_repeated_days_do_not_inflate_device_count(self):
        data = pd.concat([self.data.iloc[:60], self.data.iloc[:60].assign(date="2026-05-01")])
        model = SmartIQR("Demo").fit(data)
        self.assertEqual(model.bounds.N.tolist(), [60])
        self.assertEqual(model.predict(data.iloc[:1])[0]["표시"].iloc[0], "판단 보류")
        with self.assertRaises(ValueError):
            model.fit(data, as_of="2026-10-01")

    def test_csv_and_round_trip(self):
        with TemporaryDirectory() as tmp:
            ref, test, saved = [Path(tmp) / f for f in ["ref.csv", "day.csv", "model.json"]]
            self.data.to_csv(ref, index=False)
            self.data.assign(date="2026-07-01").to_csv(test, index=False)
            bounds, day, end = collect([ref], [test])
            self.assertEqual(bounds.N.tolist(), [100])
            self.assertGreater(day.date.min(), end)
            SmartIQR("Demo").fit(self.data).save(saved)
            self.assertTrue(SmartIQR.load(saved).predict(day)[1].empty)


if __name__ == "__main__":
    unittest.main()
