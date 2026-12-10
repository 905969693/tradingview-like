"""价格缓存：未收盘日 K、重叠回写、复权口径、周期投影、一致性检查。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import price_cache
import tradingview_realization_v2 as tv


def bars(dates, close, volume=1000.0, open_=None, high=None, low=None):
    index = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    close = np.asarray(close, dtype=float)
    if np.ndim(close) == 0:
        close = np.full(len(index), float(close))
    open_ = close if open_ is None else np.asarray(open_, dtype=float)
    high = close if high is None else np.asarray(high, dtype=float)
    low = close if low is None else np.asarray(low, dtype=float)
    volume = np.full(len(index), float(volume)) if np.ndim(volume) == 0 else np.asarray(volume, dtype=float)
    frame = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=index,
    )
    frame.index.name = "Date"
    return frame


def ranged(dates, close, volume=1_000_000.0):
    close = np.asarray(close, dtype=float)
    if np.ndim(close) == 0:
        close = np.full(len(pd.DatetimeIndex(pd.to_datetime(dates))), float(close))
    return bars(dates, close, volume=volume, open_=close, high=close + 1.0, low=close - 1.0)


def serve(truth):
    calls = []

    def download(ticker, start=None, end=None, period=None):
        calls.append({"start": start, "end": end, "period": period})
        data = truth
        if start is None and end is None:
            return data.copy()
        start_ts = pd.Timestamp(start) if start is not None else data.index[0]
        end_ts = pd.Timestamp(end) if end is not None else data.index[-1] + pd.Timedelta(days=1)
        return data[(data.index >= start_ts) & (data.index < end_ts)].copy()

    return download, calls


class TestDropIncomplete(unittest.TestCase):
    def test_us_hk_and_fx_session_clocks(self):
        days = ["2026-12-09", "2026-12-10"]
        frame = ranged(days, 100.0)

        before_us = pd.Timestamp("2026-12-10 15:59", tz="America/New_York")
        at_us = pd.Timestamp("2026-12-10 16:00", tz="America/New_York")
        self.assertEqual(tv.drop_incomplete_daily_bar(frame, before_us, "SPY").index[-1].date().isoformat(), "2026-12-09")
        self.assertEqual(tv.drop_incomplete_daily_bar(frame, at_us, "SPY").index[-1].date().isoformat(), "2026-12-10")

        before_hk = pd.Timestamp("2026-12-10 15:59", tz="Asia/Hong_Kong")
        at_hk = pd.Timestamp("2026-12-10 16:00", tz="Asia/Hong_Kong")
        self.assertEqual(tv.drop_incomplete_daily_bar(frame, before_hk, "1810.HK").index[-1].date().isoformat(), "2026-12-09")
        self.assertEqual(tv.drop_incomplete_daily_bar(frame, at_hk, "1810.HK").index[-1].date().isoformat(), "2026-12-10")
        # 纽约下午已是香港次日凌晨，港股昨天的日 K 已经收完。
        ny_afternoon = pd.Timestamp("2026-12-10 15:30", tz="America/New_York")
        self.assertEqual(
            tv.drop_incomplete_daily_bar(frame, ny_afternoon, "1810.HK").index[-1].date().isoformat(),
            "2026-12-10",
        )

    def test_fx_uses_utc_midnight_not_new_york_1700(self):
        self.assertEqual(tv.market_session_close("USDJPY=X"), ("UTC", 24))
        self.assertEqual(tv.market_session_close("USDJPY_X"), ("UTC", 24))
        frame = ranged(["2026-12-09", "2026-12-10"], 150.0)

        # 冬令时 18:00 纽约 = 23:00 UTC，已经过了旧的 17:00，UTC 这一天还没结束。
        winter = pd.Timestamp("2026-12-10 18:00", tz="America/New_York")
        fx = tv.drop_incomplete_daily_bar(frame, winter, "USDJPY=X")
        stock = tv.drop_incomplete_daily_bar(frame, winter, "SPY")
        self.assertEqual(fx.index[-1].date().isoformat(), "2026-12-09")
        self.assertEqual(stock.index[-1].date().isoformat(), "2026-12-10")

        at_ny_1700 = pd.Timestamp("2026-12-10 17:00", tz="America/New_York")
        self.assertEqual(
            tv.drop_incomplete_daily_bar(frame, at_ny_1700, "AUDUSD=X").index[-1].date().isoformat(),
            "2026-12-09",
        )

        # 夏令时 19:30 纽约 = 23:30 UTC，仍在 20:00 纽约（00:00 UTC）之前。
        summer = ranged(["2026-07-09", "2026-07-10"], 1.2)
        summer_now = pd.Timestamp("2026-07-10 19:30", tz="America/New_York")
        self.assertEqual(
            tv.drop_incomplete_daily_bar(summer, summer_now, "AUDUSD=X").index[-1].date().isoformat(),
            "2026-07-09",
        )

    def test_fx_bar_dated_ahead_of_new_york_is_dropped(self):
        # 00:30 UTC 已是新的一天，纽约仍是前一天下午。新日期的外汇 K 还没走完。
        now = pd.Timestamp("2026-12-11 00:30", tz="UTC")
        frame = ranged(["2026-12-10", "2026-12-11"], 150.0)
        kept = tv.drop_incomplete_daily_bar(frame, now, "USDJPY=X")
        self.assertEqual(list(kept.index.strftime("%Y-%m-%d")), ["2026-12-10"])

    def test_finished_fx_weekend_bars_stay(self):
        frame = ranged(["2026-11-27", "2026-11-28", "2026-11-29", "2026-11-30"], 150.0)
        later = pd.Timestamp("2026-12-10 12:00", tz="UTC")
        kept = tv.drop_incomplete_daily_bar(frame, later, "USDJPY=X")
        self.assertEqual(
            list(kept.index.strftime("%Y-%m-%d")),
            ["2026-11-27", "2026-11-28", "2026-11-29", "2026-11-30"],
        )
        during_sunday = pd.Timestamp("2026-11-29 23:00", tz="UTC")
        partial = tv.drop_incomplete_daily_bar(frame.iloc[:3], during_sunday, "AUDUSD=X")
        self.assertEqual(partial.index[-1].date().isoformat(), "2026-11-28")


class TestMerge(unittest.TestCase):
    def test_overlap_overwrites_intraday_snapshot_only(self):
        index = pd.bdate_range("2026-11-01", periods=30)
        truth = bars(index, 100.0, volume=500.0)
        stored = truth.copy()
        stored.iloc[-3, stored.columns.get_loc("Close")] = 110.0
        stored.iloc[5, stored.columns.get_loc("Close")] = 130.0
        merged, decision = price_cache.merge_with_fresh(stored, truth.iloc[-5:])
        self.assertEqual(decision["kind"], "mixed")
        self.assertAlmostEqual(float(merged.iloc[-3]["Close"]), 100.0)
        self.assertAlmostEqual(float(merged.iloc[5]["Close"]), 130.0)
        self.assertAlmostEqual(float(merged.iloc[0]["Close"]), 100.0)
        self.assertAlmostEqual(float(merged.iloc[0]["Volume"]), 500.0)

    def test_split_rescales_history_and_inverts_volume(self):
        index = pd.bdate_range("2026-11-01", periods=30)
        truth = bars(index, 100.0, volume=300.0)
        stored = bars(index, 300.0, volume=100.0)
        merged, decision = price_cache.merge_with_fresh(stored, truth.iloc[-5:])
        self.assertEqual(decision["action"], "scale_all")
        self.assertEqual(decision["kind"], "split")
        np.testing.assert_allclose(merged["Close"], 100.0, rtol=1e-6, atol=1e-4)
        np.testing.assert_allclose(merged["Open"], 100.0, rtol=1e-6, atol=1e-4)
        np.testing.assert_allclose(merged["Volume"], 300.0, rtol=1e-6, atol=1e-2)

    def test_dividend_rescales_price_and_leaves_volume(self):
        index = pd.bdate_range("2026-11-01", periods=30)
        stored = bars(index, 100.0, volume=1000.0)
        fresh = bars(index[-5:], 99.57, volume=1000.0)
        merged, decision = price_cache.merge_with_fresh(stored, fresh)
        self.assertEqual(decision["kind"], "dividend")
        self.assertEqual(decision["volume_factor"], 1.0)
        np.testing.assert_allclose(merged["Close"], 99.57, rtol=1e-6, atol=1e-4)
        np.testing.assert_allclose(merged["Volume"], 1000.0, rtol=1e-6, atol=1e-2)

    def test_split_inside_overlap_rescales_older_history(self):
        index = pd.bdate_range("2026-11-01", periods=20)
        truth = bars(index, 100.0, volume=300.0)
        stored = bars(index, 300.0, volume=100.0)
        for column in ("Open", "High", "Low", "Close"):
            stored.iloc[-2:, stored.columns.get_loc(column)] = 100.0
        stored.iloc[-2:, stored.columns.get_loc("Volume")] = 300.0
        merged, decision = price_cache.merge_with_fresh(stored, truth.iloc[-5:])
        self.assertEqual(decision["action"], "scale_before")
        self.assertEqual(decision["kind"], "split")
        np.testing.assert_allclose(merged["Close"], 100.0, rtol=1e-6, atol=1e-4)
        np.testing.assert_allclose(merged["Volume"], 300.0, rtol=1e-6, atol=1e-2)

    def test_unrecognized_ratio_does_not_rescale_history(self):
        index = pd.bdate_range("2026-11-01", periods=20)
        stored = bars(index, 100.0, volume=1000.0)
        fresh = bars(index[-5:], 770.0, volume=1000.0)
        merged, decision = price_cache.merge_with_fresh(stored, fresh)
        self.assertEqual(decision["kind"], "unrecognized")
        self.assertAlmostEqual(float(merged.iloc[0]["Close"]), 100.0)
        self.assertAlmostEqual(float(merged.iloc[-1]["Close"]), 770.0)


class TestRefresh(unittest.TestCase):
    def test_write_drops_incomplete_bars_for_each_market(self):
        index = pd.bdate_range("2026-12-01", "2026-12-10")
        truth = ranged(index, 100.0)
        download, _calls = serve(truth)
        cases = (
            ("SPY", pd.Timestamp("2026-12-10 15:30", tz="America/New_York"), "2026-12-09"),
            ("USDJPY=X", pd.Timestamp("2026-12-10 18:00", tz="America/New_York"), "2026-12-09"),
            ("1810.HK", pd.Timestamp("2026-12-10 15:30", tz="Asia/Hong_Kong"), "2026-12-09"),
            ("SPY", pd.Timestamp("2026-12-10 16:30", tz="America/New_York"), "2026-12-10"),
            ("AUDUSD=X", pd.Timestamp("2026-12-10 16:30", tz="America/New_York"), "2026-12-09"),
            ("1810.HK", pd.Timestamp("2026-12-10 16:00", tz="Asia/Hong_Kong"), "2026-12-10"),
        )
        for ticker, now, expect in cases:
            with self.subTest(ticker=ticker, now=str(now)):
                with tempfile.TemporaryDirectory() as folder:
                    price_cache.refresh_ticker(ticker, cache_dir=folder, now=now, download=download)
                    saved = price_cache.read_period(ticker, "daily", cache_dir=folder)
                    self.assertEqual(saved.index[-1].date().isoformat(), expect)
                    if expect != "2026-12-10":
                        self.assertNotIn("2026-12-10", set(saved.index.strftime("%Y-%m-%d")))

    def test_period_files_are_slices_of_one_daily(self):
        index = pd.bdate_range(end="2026-12-09", periods=800)
        truth = ranged(index, np.linspace(100.0, 180.0, len(index)))
        download, _calls = serve(truth)
        now = pd.Timestamp("2026-12-10 20:00", tz="America/New_York")
        with tempfile.TemporaryDirectory() as folder:
            result = price_cache.refresh_ticker("SPY", cache_dir=folder, now=now, download=download)
            self.assertTrue(result.saved)
            self.assertIn("5y", result.last)
            daily = price_cache.read_period("SPY", "daily", cache_dir=folder)
            for period in ("2y", "5y", "10y", "max"):
                saved = price_cache.read_period("SPY", period, cache_dir=folder)
                sliced = price_cache.slice_period(daily, period)
                pd.testing.assert_frame_equal(saved, sliced)
            two_year = price_cache.read_period("SPY", "2y", cache_dir=folder)
            self.assertLess(len(two_year), len(daily))
            loaded = tv.load_ohlcv(
                "SPY", period="2y", use_cache=True, now=now, download=download, cache_dir=folder,
            )
            pd.testing.assert_frame_equal(loaded, two_year)
            report = price_cache.check_cache(folder, include_known=False)
            self.assertEqual(report["issue_count"], 0)
            weekend = pd.bdate_range("2026-11-20", "2026-12-09").union(pd.DatetimeIndex(["2026-11-29"]))
            price_cache.write_frame(
                price_cache.cache_path("USDJPY=X", "daily", folder),
                ranged(weekend, 150.0, volume=0.0),
            )
            fx_report = price_cache.check_cache(folder, include_known=False)
            self.assertEqual(fx_report["issue_count"], 0)

    def test_old_basis_tail_triggers_full_redownload(self):
        index = pd.bdate_range("2026-10-01", periods=40)
        truth = bars(index, 99.57, volume=1000.0)
        stored = bars(index, 100.0, volume=1000.0)
        stored.iloc[-5:] = truth.iloc[-5:]
        download, calls = serve(truth)
        now = pd.Timestamp("2026-12-10 20:00", tz="America/New_York")
        with tempfile.TemporaryDirectory() as folder:
            price_cache.write_frame(price_cache.cache_path("TLT", "daily", folder), stored)
            result = price_cache.refresh_ticker("TLT", cache_dir=folder, now=now, download=download)
            self.assertEqual(result.action, "redownload")
            self.assertTrue(any(call["period"] == "max" for call in calls))
            saved = price_cache.read_period("TLT", "daily", cache_dir=folder)
            np.testing.assert_allclose(saved["Close"], 99.57, rtol=1e-6, atol=1e-4)
            np.testing.assert_allclose(saved["Volume"], 1000.0, rtol=1e-6, atol=1e-2)

    def test_split_refresh_does_not_redownload_whole_history(self):
        index = pd.bdate_range("2026-10-01", periods=40)
        truth = bars(index, 100.0, volume=300.0)
        stored = bars(index, 300.0, volume=100.0)
        download, calls = serve(truth)
        now = pd.Timestamp("2026-12-10 20:00", tz="America/New_York")
        with tempfile.TemporaryDirectory() as folder:
            price_cache.write_frame(price_cache.cache_path("SOXX", "daily", folder), stored)
            result = price_cache.refresh_ticker("SOXX", cache_dir=folder, now=now, download=download)
            self.assertEqual(result.action, "scale_all")
            self.assertFalse(any(call["period"] == "max" for call in calls))
            saved = price_cache.read_period("SOXX", "daily", cache_dir=folder)
            np.testing.assert_allclose(saved["Close"], 100.0, rtol=1e-6, atol=1e-4)
            np.testing.assert_allclose(saved["Volume"], 300.0, rtol=1e-6, atol=1e-2)
            projected = price_cache.read_period("SOXX", "max", cache_dir=folder)
            pd.testing.assert_frame_equal(projected, saved)

    def test_disputed_period_day_is_patched_from_download(self):
        index = pd.bdate_range("2026-09-01", periods=60)
        truth = ranged(index, 100.0)
        longest = truth.copy()
        bad_at = index[20]
        longest.loc[bad_at, "Close"] = 110.0
        shorter = truth.loc[index[10]:].copy()
        download, _calls = serve(truth)
        now = pd.Timestamp("2026-12-10 20:00", tz="America/New_York")
        with tempfile.TemporaryDirectory() as folder:
            price_cache.write_frame(price_cache.cache_path("SPY", "max", folder), longest)
            price_cache.write_frame(price_cache.cache_path("SPY", "5y", folder), shorter)
            result = price_cache.refresh_ticker("SPY", cache_dir=folder, now=now, download=download)
            self.assertTrue(result.saved)
            saved = price_cache.read_period("SPY", "daily", cache_dir=folder)
            self.assertAlmostEqual(float(saved.loc[bad_at, "Close"]), 100.0)
            for period in ("2y", "5y", "10y", "max"):
                projected = price_cache.read_period("SPY", period, cache_dir=folder)
                self.assertAlmostEqual(float(projected.loc[bad_at, "Close"]), 100.0)

    def test_many_disputed_days_redownload(self):
        index = pd.bdate_range("2026-09-01", periods=60)
        truth = ranged(index, 50.0)
        longest = truth.copy()
        longest.iloc[10:30, longest.columns.get_loc("Close")] = 80.0
        shorter = truth.copy()
        download, calls = serve(truth)
        now = pd.Timestamp("2026-12-10 20:00", tz="America/New_York")
        with tempfile.TemporaryDirectory() as folder:
            price_cache.write_frame(price_cache.cache_path("QQQ", "max", folder), longest)
            price_cache.write_frame(price_cache.cache_path("QQQ", "10y", folder), shorter)
            result = price_cache.refresh_ticker("QQQ", cache_dir=folder, now=now, download=download)
            self.assertEqual(result.action, "redownload")
            self.assertEqual(calls[0]["period"], "max")
            saved = price_cache.read_period("QQQ", "daily", cache_dir=folder)
            np.testing.assert_allclose(saved["Close"], truth["Close"], rtol=1e-6, atol=1e-4)

    def test_download_failure_keeps_existing_cache(self):
        index = pd.bdate_range("2026-12-01", periods=10)
        stored = ranged(index, 70.0)
        now = pd.Timestamp("2026-12-20 20:00", tz="America/New_York")

        def download(ticker, start=None, end=None, period=None):
            raise RuntimeError("offline")

        with tempfile.TemporaryDirectory() as folder:
            path = price_cache.cache_path("GLD", "daily", folder)
            price_cache.write_frame(path, stored)
            result = price_cache.refresh_ticker("GLD", cache_dir=folder, now=now, download=download)
            self.assertFalse(result.saved)
            self.assertTrue(result.errors)
            kept = price_cache.read_frame(path)
            pd.testing.assert_frame_equal(kept, price_cache._normalize_index(stored))


class TestConsistency(unittest.TestCase):
    def test_known_replicas_omit_abandoned_ratio_momentum(self):
        self.assertFalse(any("ratio-momentum" in path.parts for path in price_cache.KNOWN_REPLICA_DIRS))
        saved = price_cache.os.environ.get("PRICE_CACHE_REPLICAS")
        price_cache.os.environ["PRICE_CACHE_REPLICAS"] = ""
        try:
            scanned = price_cache.replica_directories(include_known=True)
        finally:
            if saved is None:
                price_cache.os.environ.pop("PRICE_CACHE_REPLICAS", None)
            else:
                price_cache.os.environ["PRICE_CACHE_REPLICAS"] = saved
        self.assertFalse(any("ratio-momentum" in path.parts for path in scanned))

    def test_report_finds_planted_differences(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "cache"
            replica = Path(folder) / "replica"
            cache.mkdir()
            replica.mkdir()
            index = pd.bdate_range("2026-09-01", periods=40)
            base = ranged(index, 100.0)

            spy = base.copy()
            price_cache.write_frame(price_cache.cache_path("SPY", "daily", cache), spy)
            spy_5y = spy.copy()
            spy_5y.iloc[8, spy_5y.columns.get_loc("Close")] = 107.52
            price_cache.write_frame(price_cache.cache_path("SPY", "5y", cache), spy_5y)

            wednesday = next(day for day in index if day.weekday() == 2)
            tlt_index = index.delete(index.get_loc(wednesday))
            price_cache.write_frame(price_cache.cache_path("TLT", "daily", cache), ranged(tlt_index, 90.0))

            gld = base.copy()
            gld.iloc[4, gld.columns.get_loc("Open")] = 10.0
            gld.iloc[4, gld.columns.get_loc("Low")] = 12.0
            gld.iloc[4, gld.columns.get_loc("High")] = 14.0
            gld.iloc[4, gld.columns.get_loc("Close")] = 13.0
            price_cache.write_frame(price_cache.cache_path("GLD", "daily", cache), gld)

            uso = base.copy()
            uso.iloc[15, uso.columns.get_loc("Volume")] = 0.0
            price_cache.write_frame(price_cache.cache_path("USO", "daily", cache), uso)

            price_cache.write_frame(price_cache.cache_path("EEM", "daily", cache), base)
            eem_copy = base.copy()
            eem_copy.iloc[6, eem_copy.columns.get_loc("Close")] = 101.0
            price_cache.write_frame(price_cache.cache_path("EEM", "max", replica), eem_copy)

            qqq = base.copy()
            dropped = index[12]
            price_cache.write_frame(price_cache.cache_path("QQQ", "daily", cache), qqq)
            price_cache.write_frame(
                price_cache.cache_path("QQQ", "2y", cache),
                qqq[qqq.index != dropped],
            )

            fx_index = pd.bdate_range("2026-11-23", "2026-12-04").union(pd.DatetimeIndex(["2026-11-29"]))
            price_cache.write_frame(
                price_cache.cache_path("USDJPY=X", "daily", cache),
                ranged(fx_index, 150.0, volume=0.0),
            )

            report = price_cache.write_consistency_report(
                cache_dir=cache, replica_dirs=[replica], include_known=False,
            )
            kinds = {issue["kind"] for issue in report["issues"]}
            self.assertIn("period_mismatch", kinds)
            self.assertIn("missing_session", kinds)
            self.assertIn("ohlc_invalid", kinds)
            self.assertIn("volume_low", kinds)
            self.assertIn("replica_mismatch", kinds)
            self.assertIn("period_gap", kinds)
            text = "\n".join(issue["detail"] for issue in report["issues"])
            self.assertIn("最低价高于开盘价", text)
            self.assertIn("成交量异常偏低", text)
            self.assertNotIn("USDJPY_X", text)
            loaded = json.loads(Path(report["path"]).read_text())
            self.assertEqual(loaded["issue_count"], report["issue_count"])
            self.assertGreater(report["issue_count"], 0)
            log = "\n".join(price_cache.format_consistency_log(report))
            self.assertIn("CONSISTENCY 发现", log)


class TestDailyUpdate(unittest.TestCase):
    def test_refresh_caches_returns_period_dates(self):
        index = pd.bdate_range(end="2026-12-09", periods=20)
        truth = ranged(index, 80.0)
        download, _calls = serve(truth)
        now = pd.Timestamp("2026-12-10 20:00", tz="America/New_York")
        with tempfile.TemporaryDirectory() as folder:
            original = tv.CACHE_DIR
            tv.CACHE_DIR = Path(folder)
            try:
                import daily_update

                last, errors = daily_update.refresh_caches("SPY", now=now, download=download)
            finally:
                tv.CACHE_DIR = original
            self.assertEqual(errors, [])
            self.assertEqual(last["5y"], "2026-12-09")
            self.assertTrue((Path(folder) / "SPY_daily.csv").is_file())
            self.assertTrue((Path(folder) / "SPY_5y.csv").is_file())


if __name__ == "__main__":
    unittest.main()
