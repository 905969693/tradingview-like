"""唯一日线缓存。

每个标的只维护一份日线 ``{safe}_daily.csv``。``2y`` / ``5y`` / ``10y`` / ``max``
是从这份日线截出来的投影，写完后同步到原来的 ``{safe}_{period}.csv``，
让仍按周期文件名读取的下游（本仓库看板、momo 的 cta、Position-Sizing）不用改代码。

写入前会丢掉该标的尚未走完的最后一根日 K。股票按交易所收盘时间。
外汇跟 Yahoo 日线一样按 UTC 日历日切，要到次日 00:00 UTC 才算走完，不用纽约 17:00。
增量更新会重下最近几个交易日：重叠段的新旧收盘比接近 1
时只覆盖这个窗口；整段重叠一致且符合拆股或分红系数时，按该比例调整已存历史
（拆股同时把成交量按价格系数的倒数调整）。近期已经是新口径、更早的历史仍是旧口径时，
整段重新下载，避免只改最近几天、在拼接处留下台阶。
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

OHLCV = ("Open", "High", "Low", "Close", "Volume")
PRICE_PERIODS = ("2y", "5y", "10y", "max")
CANONICAL_PERIOD = "daily"
PERIOD_YEARS = {"2y": 2, "5y": 5, "10y": 10}
OVERLAP_BARS = 5
# 重叠日收盘比落在这个带宽里，视为没有复权，只覆盖窗口（含盘中快照修正）。
NEAR_ONE = 0.002
# 同一簇里的比例相对中位数的最大偏离。分红/拆股在整段重叠上应几乎是同一个数。
CLUSTER_TOL = 0.003
MIN_RATIO_DAYS = 3
# 成交量比接近 1：分红（价格调整、成交量不动）。明显偏离 1 且接近价格系数的倒数：拆股。
VOLUME_FLAT_TOL = 0.35
VOLUME_SPLIT_TOL = 0.35
# 已知拆股比（新价格 / 旧价格）的相对容差，分子分母取 1..12。
SPLIT_RATIO_TOL = 0.015
# 迁移时各周期文件互相矛盾的日期超过这个数，就整段重下，不再逐日打补丁。
FULL_REDOWNLOAD_DISPUTED = 15
# 收盘、成交量比对容差。CSV 往返的浮点噪声应落在里面，盘中快照和复权台阶不会。
CLOSE_RTOL = 1e-5
CLOSE_ATOL = 1e-4
VOLUME_RTOL = 1e-4
VOLUME_ATOL = 1.0
# 成交量低于附近中位数的这个比例，记为异常偏低。外汇成交量经常是 0，不查。
VOLUME_LOW_RATIO = 0.05
REPORT_NAME = "cache_consistency_report.json"
MAX_REPORT_ISSUES = 400

# 其他项目可能各存一份 {ticker}_{period}.csv。目录不存在就跳过，只读不写。
# Position-Sizing 的 cache_regime 是冻结研究副本，不在这里，避免每天把已知历史差异报成新问题。
KNOWN_REPLICA_DIRS = (
    Path("/Users/yanyunfeng/文稿/tradingview/cache"),
    Path("/Users/yanyunfeng/文稿/cta/cache"),
    Path("/Users/yanyunfeng/文稿/dual-momentum/cache"),
    Path("/Users/yanyunfeng/文稿/spy-z125-sma30/cache"),
    Path("/workspace/tradingview-like/cache"),
    Path("/workspace/tradingview/cache"),
    Path("/workspace/cta/cache"),
    Path("/workspace/dual-momentum/cache"),
    Path("/workspace/ratio-momentum/cache"),
    Path("/workspace/spy-z125-sma30/cache"),
)


class RefreshResult:
    def __init__(self, last, errors, action, detail, saved, notable, cache_dir):
        self.last = last
        self.errors = errors
        self.action = action
        self.detail = detail
        self.saved = saved
        self.notable = notable
        self.cache_dir = cache_dir


def _tv():
    import tradingview_realization_v2 as tv

    return tv


def empty_ohlcv():
    return pd.DataFrame(columns=list(OHLCV))


def _normalize_index(df):
    if df is None or len(df) == 0:
        return empty_ohlcv()
    out = df.loc[:, list(OHLCV)].copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = pd.DatetimeIndex(idx).normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.index.name = "Date"
    return out


def _as_frame(df):
    if df is None or len(df) == 0:
        return empty_ohlcv()
    tv = _tv()
    return _normalize_index(tv._to_ohlcv(df))


def _drop_incomplete(df, now, ticker):
    if df is None or len(df) == 0:
        return empty_ohlcv()
    kept = _tv().drop_incomplete_daily_bar(df, now=now, ticker=ticker)
    return _normalize_index(kept)


def safe_name(ticker):
    return _tv().safe_chart_name(ticker)


def cache_path(ticker, period, cache_dir):
    return Path(cache_dir) / f"{safe_name(ticker)}_{period}.csv"


def read_frame(path):
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    return _as_frame(frame)


def write_frame(path, df):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = _normalize_index(df)
    out.to_csv(path)
    return out


def slice_period(df, period, as_of=None):
    """按日历年从唯一日线截取。max / daily 就是全长。截止日默认用最后一根已存日 K。"""
    out = _normalize_index(df) if df is not None and len(df) else empty_ohlcv()
    if out.empty or period in (None, "", CANONICAL_PERIOD, "max"):
        return out
    years = PERIOD_YEARS.get(period)
    if years is None:
        raise ValueError(f"未知周期 {period}")
    as_of_ts = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp(out.index[-1]).normalize()
    start = as_of_ts - pd.DateOffset(years=years)
    return out.loc[out.index >= start].copy()


def _is_fx(ticker):
    name = str(ticker or "").upper().replace("-", "_")
    return name.endswith("=X") or name.endswith("_X")


def _close_match(left, right):
    return np.isclose(left, right, rtol=CLOSE_RTOL, atol=CLOSE_ATOL, equal_nan=False)


def _volume_match(left, right):
    return np.isclose(left, right, rtol=VOLUME_RTOL, atol=VOLUME_ATOL, equal_nan=False)


def _is_split_ratio(ratio):
    if not np.isfinite(ratio) or ratio <= 0:
        return False
    for num in range(1, 13):
        for den in range(1, 13):
            if num == den:
                continue
            target = num / den
            if abs(ratio - target) / target <= SPLIT_RATIO_TOL:
                return True
    return False


def _consistent(values):
    vals = np.asarray(list(values), dtype=float)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if len(vals) < MIN_RATIO_DAYS:
        return False
    med = float(np.median(vals))
    if med <= 0:
        return False
    return bool(np.all(np.abs(vals - med) / med <= CLUSTER_TOL))


def _classify_factor(price_factor, vol_median):
    """返回 (kind, price_factor, volume_factor)。kind 为 split / dividend / unrecognized。"""
    if not np.isfinite(price_factor) or price_factor <= 0:
        return "unrecognized", 1.0, 1.0
    known = _is_split_ratio(price_factor)
    if vol_median is not None and np.isfinite(vol_median):
        expected_vol = 1.0 / price_factor
        split_vol = abs(vol_median - expected_vol) / abs(expected_vol) <= VOLUME_SPLIT_TOL
        flat_vol = abs(vol_median - 1.0) <= VOLUME_FLAT_TOL
        if split_vol and not flat_vol:
            return "split", float(price_factor), float(expected_vol)
        if flat_vol and 0.5 <= price_factor <= 1.5 and not known:
            return "dividend", float(price_factor), 1.0
        return "unrecognized", float(price_factor), 1.0
    if known:
        return "split", float(price_factor), float(1.0 / price_factor)
    if 0.5 <= price_factor <= 1.5:
        return "dividend", float(price_factor), 1.0
    return "unrecognized", float(price_factor), 1.0


def _decision(action, kind, price_factor=1.0, volume_factor=1.0, cut=None, overlap_days=0):
    return {
        "action": action,
        "kind": kind,
        "price_factor": float(price_factor),
        "volume_factor": float(volume_factor),
        "cut": None if cut is None else pd.Timestamp(cut),
        "overlap_days": int(overlap_days),
    }


def _detail_for(decision):
    kind = decision["kind"]
    action = decision["action"]
    if action == "scale_all":
        return (
            f"{_kind_label(kind)}：整段已存历史价格×{decision['price_factor']:.6f}，"
            f"成交量×{decision['volume_factor']:.6f}"
        )
    if action == "scale_before":
        cut = pd.Timestamp(decision["cut"]).date().isoformat()
        return (
            f"{_kind_label(kind)}：{cut} 之前的历史价格×{decision['price_factor']:.6f}，"
            f"成交量×{decision['volume_factor']:.6f}"
        )
    if kind == "unrecognized":
        return (
            f"重叠收盘比 {decision['price_factor']:.6f} 不能确认是拆股或分红，只覆盖最近窗口"
        )
    if kind == "unchanged":
        return "重叠收盘比接近 1，覆盖最近窗口"
    if kind == "mixed":
        return "重叠日收盘比不一致，只覆盖最近窗口"
    if action == "append":
        return "追加新日期"
    if action == "empty_fresh":
        return "没有新的日线"
    return action


def _kind_label(kind):
    return {"split": "拆股", "dividend": "分红复权", "unrecognized": "未识别比例"}.get(kind, kind)


def analyze_overlap(stored, fresh):
    """比较重叠日的收盘比和成交量比，决定覆盖窗口还是调整历史口径。不改数据。"""
    stored = _normalize_index(stored)
    fresh = _normalize_index(fresh)
    if fresh.empty:
        return _decision("empty_fresh", "empty_fresh")
    if stored.empty:
        return _decision("append", "append", overlap_days=0)
    common = stored.index.intersection(fresh.index).sort_values()
    if len(common) == 0:
        return _decision("append", "append")
    old = stored.loc[common]
    new = fresh.loc[common]
    price = new["Close"].astype(float) / old["Close"].astype(float).replace(0, np.nan)
    price = price.replace([np.inf, -np.inf], np.nan)
    vol_old = old["Volume"].astype(float)
    vol = (new["Volume"].astype(float) / vol_old).where(vol_old > 0)
    vol = vol.replace([np.inf, -np.inf], np.nan)
    finite = price.dropna()
    if len(finite) < MIN_RATIO_DAYS:
        return _decision("overwrite", "mixed", overlap_days=len(common))
    near = (price - 1.0).abs() <= NEAR_ONE
    near = near & price.notna()
    far = price.notna() & ~near
    if not far.any():
        return _decision("overwrite", "unchanged", overlap_days=len(common))
    if not near.any():
        if _consistent(finite):
            vol_med = _volume_median(vol)
            kind, pf, vf = _classify_factor(float(np.median(finite)), vol_med)
            if kind in ("split", "dividend"):
                return _decision("scale_all", kind, pf, vf, overlap_days=len(common))
            return _decision("overwrite", "unrecognized", float(np.median(finite)), overlap_days=len(common))
        return _decision("overwrite", "mixed", overlap_days=len(common))

    flags = []
    for ts in common:
        value = price.loc[ts]
        if pd.isna(value):
            flags.append(None)
        elif abs(float(value) - 1.0) <= NEAR_ONE:
            flags.append(True)
        else:
            flags.append(False)
    if None in flags or not _far_then_near(flags):
        return _decision("overwrite", "mixed", overlap_days=len(common))
    cut_i = flags.index(True)
    prefix = common[:cut_i]
    if len(prefix) < MIN_RATIO_DAYS or not _consistent(price.loc[prefix]):
        return _decision("overwrite", "mixed", overlap_days=len(common))
    vol_med = _volume_median(vol.loc[prefix])
    kind, pf, vf = _classify_factor(float(np.median(price.loc[prefix].astype(float))), vol_med)
    # 只在重叠段前半段偏离时，要求是拆股，或很小的分红系数。
    # 几个交易日碰巧同一方向的盘中偏差不能把更早的历史一起放大；
    # 真的大幅分红会在更早的锚点上被看出来，再整段重下。
    if kind == "split" or (kind == "dividend" and abs(pf - 1.0) <= 0.05):
        return _decision("scale_before", kind, pf, vf, cut=common[cut_i], overlap_days=len(common))
    return _decision("overwrite", "mixed", overlap_days=len(common))


def _volume_median(vol):
    vals = vol.dropna().astype(float)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if len(vals) < MIN_RATIO_DAYS:
        return None
    return float(np.median(vals))


def _far_then_near(flags):
    """重叠日按时间先是旧口径（False），之后是新口径（True），只切换一次。"""
    if not flags or True not in flags or False not in flags:
        return False
    seen_near = False
    for flag in flags:
        if flag is True:
            seen_near = True
        elif seen_near:
            return False
    return True


def scale_ohlcv(df, price_factor, volume_factor):
    out = _normalize_index(df)
    if out.empty:
        return out
    scaled = out.copy()
    for col in ("Open", "High", "Low", "Close"):
        scaled[col] = scaled[col].astype(float) * float(price_factor)
    scaled["Volume"] = scaled["Volume"].astype(float) * float(volume_factor)
    return scaled


def merge_with_fresh(stored, fresh):
    """按重叠比例调整 stored，再用 fresh 覆盖重叠日期并接上更新的日期。"""
    stored = _normalize_index(stored)
    fresh = _normalize_index(fresh)
    decision = analyze_overlap(stored, fresh)
    if decision["action"] == "empty_fresh":
        return stored, decision
    if decision["action"] == "append" and stored.empty:
        return fresh, decision
    base = stored
    if decision["action"] == "scale_all":
        base = scale_ohlcv(stored, decision["price_factor"], decision["volume_factor"])
    elif decision["action"] == "scale_before":
        base = stored.copy()
        mask = base.index < pd.Timestamp(decision["cut"]).normalize()
        if bool(mask.any()):
            scaled = scale_ohlcv(base.loc[mask], decision["price_factor"], decision["volume_factor"])
            base.loc[mask, list(OHLCV)] = scaled.loc[:, list(OHLCV)].to_numpy()
    if fresh.empty:
        return base, decision
    merged = pd.concat([base, fresh])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    merged.index.name = "Date"
    return _normalize_index(merged), decision


def _load_period_frames(ticker, cache_dir):
    frames = {}
    for period in (CANONICAL_PERIOD,) + PRICE_PERIODS:
        path = cache_path(ticker, period, cache_dir)
        if path.is_file():
            frames[period] = read_frame(path)
    return frames


def _assemble_legacy(frames):
    """还没有唯一日线时，用起始日最早的周期文件打底，并记下互相矛盾的日期。"""
    usable = {period: df for period, df in frames.items() if period != CANONICAL_PERIOD and len(df)}
    if not usable:
        return empty_ohlcv(), []
    best = min(usable, key=lambda period: (usable[period].index[0], -len(usable[period]), period))
    base = usable[best].copy()
    disputed = []
    for period, other in usable.items():
        if period == best or other.empty:
            continue
        extra = other[other.index > base.index.max()]
        if len(extra):
            base = pd.concat([base, extra])
            base = base[~base.index.duplicated(keep="last")].sort_index()
            base.index.name = "Date"
        common = base.index.intersection(other.index)
        if len(common) == 0:
            continue
        left = base.loc[common, "Close"].astype(float).to_numpy()
        right = other.loc[common, "Close"].astype(float).to_numpy()
        bad = ~_close_match(left, right)
        disputed.extend(list(pd.DatetimeIndex(common)[bad]))
    disputed = sorted(set(pd.Timestamp(ts).normalize() for ts in disputed))
    return _normalize_index(base), disputed


def load_stored(ticker, cache_dir):
    frames = _load_period_frames(ticker, cache_dir)
    daily = frames.get(CANONICAL_PERIOD)
    if daily is not None and len(daily):
        return daily, []
    return _assemble_legacy(frames)


def sync_period_files(ticker, daily, cache_dir, as_of=None):
    """把唯一日线写成 daily，并覆盖 2y/5y/10y/max 投影。"""
    stored = _normalize_index(daily)
    cache_dir = Path(cache_dir)
    write_frame(cache_path(ticker, CANONICAL_PERIOD, cache_dir), stored)
    as_of_ts = pd.Timestamp(stored.index[-1]) if len(stored) else as_of
    for period in PRICE_PERIODS:
        write_frame(cache_path(ticker, period, cache_dir), slice_period(stored, period, as_of=as_of_ts))
    return stored


def last_dates(daily):
    stored = _normalize_index(daily)
    if stored.empty:
        return {}
    as_of = stored.index[-1]
    out = {CANONICAL_PERIOD: pd.Timestamp(as_of).date().isoformat()}
    for period in PRICE_PERIODS:
        sliced = slice_period(stored, period, as_of=as_of)
        if len(sliced):
            out[period] = pd.Timestamp(sliced.index[-1]).date().isoformat()
    return out


def read_period(ticker, period, cache_dir=None):
    """读某个周期。有投影文件就读它，否则从唯一日线截。"""
    cache_dir = Path(cache_dir or _tv().CACHE_DIR)
    period = period or _tv().PERIOD
    path = cache_path(ticker, period, cache_dir)
    if path.is_file():
        return read_frame(path)
    daily_path = cache_path(ticker, CANONICAL_PERIOD, cache_dir)
    if daily_path.is_file():
        return slice_period(read_frame(daily_path), period)
    raise FileNotFoundError(path)


def default_download(ticker, start=None, end=None, period=None):
    """向 Yahoo 要复权日线。end 与 yfinance 一样是开区间。"""
    yf = _tv().yf
    kwargs = {"interval": "1d", "auto_adjust": True, "progress": False}
    if start is None and end is None and period:
        kwargs["period"] = period
    else:
        if start is not None:
            kwargs["start"] = start
        if end is not None:
            kwargs["end"] = end
        if "start" not in kwargs and period:
            kwargs["period"] = period
    raw = yf.download(ticker, **kwargs)
    if raw is None or getattr(raw, "empty", True):
        return empty_ohlcv()
    return _as_frame(raw)


def _call_download(download, ticker, errors, **kwargs):
    try:
        return _as_frame(download(ticker, **kwargs))
    except Exception as exc:
        label = kwargs.get("period") or kwargs.get("start") or "download"
        errors.append(f"下载失败（{label}）: {exc}")
        return empty_ohlcv()


def _history_before(stored, start):
    if stored.empty:
        return stored
    return stored[stored.index < pd.Timestamp(start).normalize()]


def refresh_ticker(ticker, cache_dir=None, now=None, download=None, overlap_bars=OVERLAP_BARS):
    """更新唯一日线并同步各周期文件。下载失败时不改已有缓存。"""
    cache_dir = Path(cache_dir or _tv().CACHE_DIR)
    download = download or default_download
    errors = []
    stored, disputed = load_stored(ticker, cache_dir)
    stored = _drop_incomplete(stored, now, ticker)
    had_canonical = cache_path(ticker, CANONICAL_PERIOD, cache_dir).is_file()

    def finish(frame, action, detail, notable):
        frame = _drop_incomplete(frame, now, ticker)
        if frame.empty:
            errors.append(f"{ticker}: 没有可写入的日线")
            return RefreshResult(last_dates(stored), errors, action, detail, False, True, cache_dir)
        sync_period_files(ticker, frame, cache_dir)
        return RefreshResult(last_dates(frame), errors, action, detail, True, notable, cache_dir)

    def unchanged(action, detail, notable=False):
        return RefreshResult(last_dates(stored), errors, action, detail, False, notable or bool(errors), cache_dir)

    if stored.empty:
        fresh = _drop_incomplete(_call_download(download, ticker, errors, period="max"), now, ticker)
        if fresh.empty:
            if not errors:
                errors.append(f"{ticker}: 没有下载到日线")
            return unchanged("empty", "没有本地下载结果", notable=True)
        return finish(fresh, "download", "新建唯一日线", notable=False)

    if len(disputed) > FULL_REDOWNLOAD_DISPUTED:
        fresh = _drop_incomplete(_call_download(download, ticker, errors, period="max"), now, ticker)
        if not fresh.empty:
            return finish(
                fresh,
                "redownload",
                f"各周期文件有 {len(disputed)} 天收盘不一致，已整段重新下载",
                notable=True,
            )
        errors.append(f"{ticker}: 周期文件分歧过多，整段重新下载失败，未改写缓存")
        return unchanged("redownload", "整段重新下载失败", notable=True)

    start = stored.index[max(0, len(stored) - int(overlap_bars))]
    start_iso = pd.Timestamp(start).date().isoformat()
    fresh = _drop_incomplete(_call_download(download, ticker, errors, start=start_iso), now, ticker)
    if not fresh.empty:
        fresh = fresh[fresh.index >= pd.Timestamp(start).normalize()]
    if fresh.empty:
        if not errors:
            errors.append(f"{ticker}: 重叠窗口没有下载到日线")
        if not had_canonical:
            errors.append(f"{ticker}: 下载失败，未把旧的多份周期缓存收成唯一日线")
        return unchanged("empty_fresh", "重叠窗口没有新数据", notable=True)

    merged, decision = merge_with_fresh(stored, fresh)
    action = decision["action"]
    detail = _detail_for(decision)
    notable = action in ("scale_all", "scale_before") or decision["kind"] == "unrecognized"

    if decision["kind"] in ("unchanged", "mixed", "unrecognized"):
        head = _history_before(stored, start)
        if len(head) >= MIN_RATIO_DAYS:
            anchor_src = head.iloc[:MIN_RATIO_DAYS]
            anchor_end = (pd.Timestamp(anchor_src.index[-1]) + pd.Timedelta(days=1)).date().isoformat()
            anchor = _call_download(
                download,
                ticker,
                errors,
                start=pd.Timestamp(anchor_src.index[0]).date().isoformat(),
                end=anchor_end,
            )
            anchor = _drop_incomplete(anchor, now, ticker)
            if not anchor.empty:
                _anchor_frame, anchor_decision = merge_with_fresh(anchor_src, anchor)
                if anchor_decision["kind"] in ("split", "dividend"):
                    full = _drop_incomplete(
                        _call_download(download, ticker, errors, period="max"), now, ticker
                    )
                    reason = (
                        "近期重叠收盘比接近 1，但更早的历史相对新下载的比例为 "
                        f"{anchor_decision['price_factor']:.6f}（{_kind_label(anchor_decision['kind'])}），"
                        "已整段重新下载"
                    )
                    if not full.empty:
                        return finish(full, "redownload", reason, notable=True)
                    errors.append(f"{ticker}: 历史复权口径不一致，整段重新下载失败")
                    detail = reason + "，失败，暂时保留重叠修正后的缓存"
                    notable = True

    if disputed and action != "redownload":
        patch_start = pd.Timestamp(min(disputed)).date().isoformat()
        patch_end = (pd.Timestamp(max(disputed)) + pd.Timedelta(days=1)).date().isoformat()
        patch = _drop_incomplete(
            _call_download(download, ticker, errors, start=patch_start, end=patch_end),
            now,
            ticker,
        )
        wanted = pd.DatetimeIndex(disputed)
        common = patch.index.intersection(wanted).intersection(merged.index) if len(patch) else wanted[:0]
        common = pd.DatetimeIndex(common).sort_values()
        if len(common):
            merged = merged.copy()
            merged.loc[common, list(OHLCV)] = patch.loc[common, list(OHLCV)].to_numpy()
            detail = (detail + "；" if detail else "") + f"用新下载回补 {len(common)} 天周期文件分歧"
            notable = True
            if action in ("overwrite", "unchanged", "append", "empty_fresh"):
                action = "patch"

    return finish(merged, action, detail, notable)


def load_ohlcv(ticker, period=None, use_cache=True, now=None, download=None, cache_dir=None):
    """读日线。use_cache 时先更新唯一日线再按周期截取；否则只下载、不写缓存。"""
    tv = _tv()
    period = period or tv.PERIOD
    download = download or default_download
    cache_dir = Path(cache_dir or tv.CACHE_DIR)
    if not use_cache:
        raw = download(ticker, period="max" if period == CANONICAL_PERIOD else period)
        df = _drop_incomplete(_as_frame(raw), now, ticker)
        if df.empty:
            raise ValueError(f"no data for {ticker}")
        return df
    result = refresh_ticker(ticker, cache_dir=cache_dir, now=now, download=download)
    try:
        return read_period(ticker, period, cache_dir=cache_dir)
    except FileNotFoundError:
        if result.errors:
            raise ValueError(f"no data for {ticker}: {'; '.join(result.errors)}") from None
        raise ValueError(f"no data for {ticker}") from None


def _issue(ticker, kind, detail, date=None, **extra):
    row = {"ticker": ticker, "kind": kind, "detail": detail}
    if date is not None:
        row["date"] = date
    row.update(extra)
    return row


def _fmt_num(value):
    if pd.isna(value):
        return "nan"
    number = float(value)
    if abs(number) >= 1000:
        return f"{number:.2f}"
    return f"{number:.6g}"


def _reference_frame(frames):
    if CANONICAL_PERIOD in frames and len(frames[CANONICAL_PERIOD]):
        return CANONICAL_PERIOD, frames[CANONICAL_PERIOD]
    usable = [(period, df) for period, df in frames.items() if len(df)]
    if not usable:
        return None, empty_ohlcv()
    period, df = min(usable, key=lambda item: (item[1].index[0], -len(item[1]), item[0]))
    return period, df


def _quality_issues(ticker, df, label):
    issues = []
    if df is None or len(df) == 0:
        return issues
    index = pd.DatetimeIndex(df.index)
    for prev, curr in zip(index[:-1], index[1:]):
        gap = (pd.Timestamp(curr) - pd.Timestamp(prev)).days
        # 相隔 2 天时，中间那一天若是工作日，就是缺了一根（例如周二被跳过）。
        # 周五到周日只隔着周六，外汇缓存里的周日 K 不算缺交易日。
        if gap == 2:
            missing_ts = pd.Timestamp(prev) + pd.Timedelta(days=1)
            if missing_ts.weekday() >= 5:
                continue
            missing = missing_ts.date().isoformat()
            issues.append(_issue(
                ticker,
                "missing_session",
                f"{ticker} {label}缺少交易日 {missing}（与前后日 K 相隔 {gap} 天）",
                date=missing,
                file=label,
            ))
        elif gap > 5:
            issues.append(_issue(
                ticker,
                "missing_session",
                f"{ticker} {label}在 {pd.Timestamp(prev).date().isoformat()} 与 "
                f"{pd.Timestamp(curr).date().isoformat()} 之间相隔 {gap} 天",
                date=pd.Timestamp(prev).date().isoformat(),
                file=label,
            ))
    low = df["Low"].astype(float)
    high = df["High"].astype(float)
    open_ = df["Open"].astype(float)
    close = df["Close"].astype(float)
    checks = (
        (low > open_ + 1e-8, "最低价高于开盘价"),
        (low > close + 1e-8, "最低价高于收盘价"),
        (low > high + 1e-8, "最低价高于最高价"),
        (high + 1e-8 < open_, "最高价低于开盘价"),
        (high + 1e-8 < close, "最高价低于收盘价"),
        ((open_ <= 0) | (high <= 0) | (low <= 0) | (close <= 0), "价格不是正数"),
        (df["Volume"].astype(float) < -VOLUME_ATOL, "成交量为负"),
    )
    for mask, name in checks:
        for ts in df.index[mask.fillna(False)]:
            row = df.loc[ts]
            issues.append(_issue(
                ticker,
                "ohlc_invalid",
                f"{ticker} {label} {pd.Timestamp(ts).date().isoformat()} {name}"
                f"（O {_fmt_num(row['Open'])} H {_fmt_num(row['High'])} "
                f"L {_fmt_num(row['Low'])} C {_fmt_num(row['Close'])}）",
                date=pd.Timestamp(ts).date().isoformat(),
                file=label,
            ))
    if not _is_fx(ticker):
        volume = df["Volume"].astype(float)
        median = volume.rolling(21, center=True, min_periods=10).median()
        low_vol = (median > 0) & (volume < VOLUME_LOW_RATIO * median)
        for ts in df.index[low_vol.fillna(False)]:
            issues.append(_issue(
                ticker,
                "volume_low",
                f"{ticker} {label} {pd.Timestamp(ts).date().isoformat()} 成交量异常偏低"
                f"（{_fmt_num(volume.loc[ts])}，附近中位数 {_fmt_num(median.loc[ts])}）",
                date=pd.Timestamp(ts).date().isoformat(),
                file=label,
            ))
    return issues


def _compare_frames(ticker, left, right, kind, left_name, right_name):
    issues = []
    if left is None or right is None or len(left) == 0 or len(right) == 0:
        return issues
    common = left.index.intersection(right.index)
    if len(common):
        for field, matcher in (("Close", _close_match), ("Volume", _volume_match)):
            lv = left.loc[common, field].astype(float)
            rv = right.loc[common, field].astype(float)
            bad = ~matcher(lv.to_numpy(), rv.to_numpy())
            for ts in common[bad]:
                issues.append(_issue(
                    ticker,
                    kind,
                    f"{ticker} {left_name} 与 {right_name} {pd.Timestamp(ts).date().isoformat()} "
                    f"{'收盘' if field == 'Close' else '成交量'}不一致"
                    f"（{left_name} {_fmt_num(left.loc[ts, field])}，{right_name} {_fmt_num(right.loc[ts, field])}）",
                    date=pd.Timestamp(ts).date().isoformat(),
                    field=field,
                    left=left_name,
                    right=right_name,
                ))
    start = max(left.index.min(), right.index.min())
    end = min(left.index.max(), right.index.max())
    if start <= end:
        in_left = set(left.index[(left.index >= start) & (left.index <= end)])
        in_right = set(right.index[(right.index >= start) & (right.index <= end)])
        for ts in sorted(in_left - in_right):
            issues.append(_issue(
                ticker,
                "period_gap",
                f"{ticker} {right_name} 在 {pd.Timestamp(start).date().isoformat()} 至 "
                f"{pd.Timestamp(end).date().isoformat()} 内缺少 {pd.Timestamp(ts).date().isoformat()}",
                date=pd.Timestamp(ts).date().isoformat(),
                left=left_name,
                right=right_name,
            ))
        for ts in sorted(in_right - in_left):
            issues.append(_issue(
                ticker,
                "period_gap",
                f"{ticker} {left_name} 在 {pd.Timestamp(start).date().isoformat()} 至 "
                f"{pd.Timestamp(end).date().isoformat()} 内缺少 {pd.Timestamp(ts).date().isoformat()}",
                date=pd.Timestamp(ts).date().isoformat(),
                left=left_name,
                right=right_name,
            ))
    return issues


def tickers_in_cache(cache_dir):
    found = []
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        return found
    seen = set()
    suffixes = (CANONICAL_PERIOD,) + PRICE_PERIODS
    for path in sorted(cache_dir.glob("*.csv")):
        stem = path.name[:-4]
        for period in suffixes:
            suffix = f"_{period}"
            if stem.endswith(suffix):
                safe = stem[: -len(suffix)]
                if safe and not safe.startswith("dual_tf_backtest") and safe not in seen:
                    seen.add(safe)
                    found.append(safe)
                break
    return found


def replica_directories(extra=None, include_known=True):
    dirs = []
    if include_known:
        env = os.environ.get("PRICE_CACHE_REPLICAS", "")
        for part in env.split(os.pathsep):
            if part.strip():
                dirs.append(Path(part.strip()))
        dirs.extend(Path(path) for path in KNOWN_REPLICA_DIRS)
    if extra:
        dirs.extend(Path(path) for path in extra)
    unique = []
    seen = set()
    for path in dirs:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def check_cache(cache_dir=None, tickers=None, replica_dirs=None, include_known=True):
    """比对周期文件、副本，并检查缺口、OHLC 和异常偏低的成交量。"""
    cache_dir = Path(cache_dir or _tv().CACHE_DIR)
    names = list(tickers) if tickers is not None else tickers_in_cache(cache_dir)
    issues = []
    replicas = []
    for folder in replica_directories(replica_dirs, include_known=include_known):
        if not folder.is_dir():
            continue
        try:
            if folder.resolve() == cache_dir.resolve():
                continue
        except OSError:
            continue
        replicas.append(folder)

    for ticker in names:
        frames = {}
        for period in (CANONICAL_PERIOD,) + PRICE_PERIODS:
            path = cache_path(ticker, period, cache_dir)
            if not path.is_file():
                continue
            try:
                frames[period] = read_frame(path)
            except Exception as exc:
                issues.append(_issue(ticker, "read_error", f"{ticker} 读取 {path.name} 失败: {exc}", file=path.name))
        ref_period, ref = _reference_frame(frames)
        if ref_period is None:
            continue
        issues.extend(_quality_issues(ticker, ref, "日线" if ref_period == CANONICAL_PERIOD else ref_period))
        for period, frame in frames.items():
            if period == ref_period:
                continue
            issues.extend(_compare_frames(ticker, ref, frame, "period_mismatch", "日线" if ref_period == CANONICAL_PERIOD else ref_period, period))
        for folder in replicas:
            for period in (CANONICAL_PERIOD,) + PRICE_PERIODS:
                path = cache_path(ticker, period, folder)
                if not path.is_file():
                    continue
                local = cache_path(ticker, period, cache_dir)
                try:
                    if local.is_file() and path.resolve() == local.resolve():
                        continue
                except OSError:
                    pass
                try:
                    other = read_frame(path)
                except Exception as exc:
                    issues.append(_issue(
                        ticker, "read_error", f"{ticker} 读取副本 {path} 失败: {exc}", file=str(path),
                    ))
                    continue
                issues.extend(_compare_frames(
                    ticker, ref, other, "replica_mismatch", "本地", str(path),
                ))

    by_kind = {}
    for issue in issues:
        by_kind[issue["kind"]] = by_kind.get(issue["kind"], 0) + 1
    shown = issues[:MAX_REPORT_ISSUES]
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "cache_dir": str(cache_dir),
        "tickers_checked": len(names),
        "replica_dirs": [str(path) for path in replicas],
        "issue_count": len(issues),
        "by_kind": by_kind,
        "truncated": len(issues) > len(shown),
        "issues": shown,
    }


def write_consistency_report(cache_dir=None, tickers=None, replica_dirs=None, include_known=True, path=None):
    cache_dir = Path(cache_dir or _tv().CACHE_DIR)
    report = check_cache(
        cache_dir=cache_dir,
        tickers=tickers,
        replica_dirs=replica_dirs,
        include_known=include_known,
    )
    dest = Path(path) if path else cache_dir / REPORT_NAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    report["path"] = str(dest)
    return report


def format_consistency_log(report):
    path = report.get("path") or REPORT_NAME
    count = int(report.get("issue_count") or 0)
    lines = []
    if count == 0:
        lines.append(f"[cache] CONSISTENCY 通过（0 处差异）报告 {path}")
        return lines
    lines.append(f"[cache] CONSISTENCY 发现 {count} 处差异 报告 {path}")
    by_kind = report.get("by_kind") or {}
    if by_kind:
        lines.append("[cache] 分类：" + "，".join(f"{kind} {by_kind[kind]}" for kind in sorted(by_kind)))
    shown = 0
    for issue in report.get("issues") or []:
        if shown >= 30:
            break
        lines.append("[cache] " + issue.get("detail", ""))
        shown += 1
    if count > shown:
        lines.append(f"[cache] 其余差异见报告文件（共 {count} 处）")
    return lines
