"""
prepare_regimes.py
------------------
Builds the matched Reference (R) and Shifted (S) training regimes described in
Section III-C/D of the paper, from a raw METR-LA / PEMS-BAY .h5 file.

What it does
  1. Builds sliding windows (P = 12 inputs, Q = 12 targets, stride 1) on the
     ORIGINAL timeline, so no window ever joins non-adjacent days.
  2. Prunes every window that
       - contains non-consecutive timestamps (e.g. PEMS-BAY's missing DST hour),
       - touches a US federal holiday (actual date or observed date),
       - spans a weekday/weekend transition (Fri->Sat, Sun->Mon).
     Windows that cross midnight inside one regime (e.g. Mon->Tue) are kept.
  3. Splits the timeline chronologically into 70% / 10% / 20% train / val / test,
     with boundaries aligned to midnight. A window belongs to a split only if
     all 24 of its time steps lie inside that split (no leakage across splits).
  4. Shifted regime S : train + val = weekday windows only.
     Reference regime R: train + val = weekday AND weekend windows, subsampled to
     exactly the same size as S (stratified by calendar day, see subsample()).
  5. Test sets are identical for both regimes and come only from the held-out
     test period: test.npz (all days), test_wkday.npz, test_wkend.npz.

Output (e.g. --name METR-LA --out_root data):
  data/METR-LA-ref/   train.npz val.npz test.npz test_wkday.npz test_wkend.npz meta.json
  data/METR-LA-shift/ (same files; test files identical to -ref)

Z-score normalisation is NOT done here: util.load_dataset fits it on each
regime's own train.npz, i.e. "strictly on the training set statistics of each
training regime".

Usage
  python prepare_regimes.py --h5 data/metr-la.h5  --name METR-LA  --out_root data
  python prepare_regimes.py --h5 data/pems-bay.h5 --name PEMS-BAY --out_root data
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

# US federal holidays (actual date + observed date when it falls on a weekend).
# Both datasets are Californian (US); this list covers the full calendar years of
# both datasets so it stays correct if the date range is changed.
US_FEDERAL_HOLIDAYS = {
    # 2012 (METR-LA: Mar - Jun 2012)
    "2012-01-01": "New Year's Day", "2012-01-02": "New Year's Day (observed)",
    "2012-01-16": "Martin Luther King Jr. Day", "2012-02-20": "Washington's Birthday",
    "2012-05-28": "Memorial Day", "2012-07-04": "Independence Day",
    "2012-09-03": "Labor Day", "2012-10-08": "Columbus Day",
    "2012-11-11": "Veterans Day", "2012-11-12": "Veterans Day (observed)",
    "2012-11-22": "Thanksgiving Day", "2012-12-25": "Christmas Day",
    # 2017 (PEMS-BAY: Jan - Jun 2017)
    "2017-01-01": "New Year's Day", "2017-01-02": "New Year's Day (observed)",
    "2017-01-16": "Martin Luther King Jr. Day", "2017-02-20": "Washington's Birthday",
    "2017-05-29": "Memorial Day", "2017-07-04": "Independence Day",
    "2017-09-04": "Labor Day", "2017-10-09": "Columbus Day",
    "2017-11-10": "Veterans Day (observed)", "2017-11-11": "Veterans Day",
    "2017-11-23": "Thanksgiving Day", "2017-12-25": "Christmas Day",
}

P, Q = 12, 12
X_OFFSETS = np.arange(-(P - 1), 1)          # -11 .. 0
Y_OFFSETS = np.arange(1, Q + 1)             #   1 .. 12
WINDOW = np.arange(-(P - 1), Q + 1)         # all 24 steps of a window
STEP = np.timedelta64(5, "m")

WKDAY, WKEND, HOLIDAY = 0, 1, 2


def build_features(df, dow=False):
    """Speed + time-of-day, exactly as generate_training_data.py (in_dim = 2).
    dow=True adds a third channel: day of week as an integer, 0 = Monday ... 6 = Sunday
    (as generate_training_data.py --dow), needed only by STIGNF with day-of-week."""
    values = df.values.astype(np.float32)
    time_ind = (df.index.values - df.index.values.astype("datetime64[D]")) / np.timedelta64(1, "D")
    time_in_day = np.tile(time_ind, [1, df.shape[1], 1]).transpose((2, 1, 0))
    feats = [values[..., None], time_in_day.astype(np.float32)]
    if dow:
        day = np.tile(df.index.dayofweek.values, [1, df.shape[1], 1]).transpose((2, 1, 0))
        feats.append(day.astype(np.float32))
    return np.concatenate(feats, axis=-1)


def day_types(index):
    """Per time step: 0 = weekday, 1 = weekend, 2 = federal holiday."""
    dates = index.strftime("%Y-%m-%d")
    holiday = np.isin(dates, list(US_FEDERAL_HOLIDAYS))
    weekend = index.dayofweek.values >= 5
    out = np.where(weekend, WKEND, WKDAY)
    out[holiday] = HOLIDAY
    return out


def valid_windows(index, dtype):
    """
    Returns the end index t (last input step) of every window that survives
    pruning, its regime (0 weekday / 1 weekend), and pruning counts.
    """
    T = len(index)
    t_all = np.arange(P - 1, T - Q)                     # every possible window
    steps = t_all[:, None] + WINDOW[None, :]           # (n, 24) time indices

    # 1) consecutive 5-minute timestamps across all 24 steps
    gaps_ok = np.diff(index.values) == STEP             # (T-1,)
    consec = gaps_ok[steps[:, :-1]].all(axis=1)

    # 2) no holiday anywhere in the window
    d = dtype[steps]
    no_holiday = (d != HOLIDAY).all(axis=1)

    # 3) single regime (all weekday or all weekend)
    same_regime = (d == d[:, :1]).all(axis=1)

    keep = consec & no_holiday & same_regime
    counts = {
        "possible_windows": int(len(t_all)),
        "dropped_non_consecutive": int((~consec).sum()),
        "dropped_holiday": int((consec & ~no_holiday).sum()),
        "dropped_regime_transition": int((consec & no_holiday & ~same_regime).sum()),
        "kept": int(keep.sum()),
    }
    return t_all[keep], d[keep, 0], counts


def split_bounds(index):
    """Chronological 70/10/20 split of whole calendar days -> step-index ranges."""
    days = index.normalize().unique()
    n_days = len(days)
    n_test = int(round(0.2 * n_days))
    n_train = int(round(0.7 * n_days))
    n_val = n_days - n_train - n_test
    day_of_step = np.searchsorted(days.values, index.normalize().values)
    ranges = {}
    for name, lo, hi in [("train", 0, n_train),
                         ("val", n_train, n_train + n_val),
                         ("test", n_train + n_val, n_days)]:
        steps = np.where((day_of_step >= lo) & (day_of_step < hi))[0]
        ranges[name] = (int(steps.min()), int(steps.max()))   # inclusive
    day_ranges = {
        "train": (str(days[0].date()), str(days[n_train - 1].date())),
        "val": (str(days[n_train].date()), str(days[n_train + n_val - 1].date())),
        "test": (str(days[n_train + n_val].date()), str(days[-1].date())),
    }
    return ranges, day_ranges, n_days


def in_split(t, rng):
    lo, hi = rng
    return (t + WINDOW[0] >= lo) & (t + WINDOW[-1] <= hi)


def subsample(t, index, target, seed):
    """
    Size-matched subsample of the Reference pool (keeps R statistically
    representative of "all days"):
      - stratified by calendar day: every day keeps the same fraction of its
        windows (largest-remainder rounding hits the target exactly), so the
        weekday/weekend mix, the spread over the months and per-day coverage
        are all preserved;
      - within a day, windows are taken at evenly spaced positions with a random
        offset (systematic sampling), so time-of-day coverage stays uniform.
    Fixed seed -> the same R subset for every variant and every model seed,
    which keeps all comparisons paired.
    """
    if target >= len(t):
        return np.sort(t)
    rng = np.random.default_rng(seed)
    day = index[t].normalize().values
    uniq, inv, sizes = np.unique(day, return_inverse=True, return_counts=True)
    quota = sizes * (target / len(t))
    alloc = np.floor(quota).astype(int)
    short = target - alloc.sum()
    if short > 0:
        order = np.argsort(-(quota - alloc), kind="stable")
        alloc[order[:short]] += 1
    chosen = []
    for k in range(len(uniq)):
        members = np.sort(t[inv == k])
        m = alloc[k]
        if m == 0:
            continue
        step = len(members) / m
        pos = (rng.uniform(0, step) + step * np.arange(m)).astype(int)
        chosen.append(members[np.minimum(pos, len(members) - 1)])
    out = np.sort(np.concatenate(chosen))
    assert len(out) == target and len(np.unique(out)) == target
    return out


def save_split(path, data, index, t):
    x = data[t[:, None] + X_OFFSETS[None, :]]
    y = data[t[:, None] + Y_OFFSETS[None, :]]
    np.savez_compressed(
        path, x=x, y=y,
        x_offsets=X_OFFSETS.reshape(-1, 1), y_offsets=Y_OFFSETS.reshape(-1, 1),
        t=index.values[t].astype("datetime64[m]").astype(str),   # window end times
    )
    return x.shape


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", required=True, help="raw traffic file, e.g. data/metr-la.h5")
    ap.add_argument("--name", required=True, help="dataset name, e.g. METR-LA or PEMS-BAY")
    ap.add_argument("--out_root", default="data", help="folder that receives <name>-ref and <name>-shift")
    ap.add_argument("--end", default=None, help="optional last date to keep (YYYY-MM-DD), to truncate trailing days")
    ap.add_argument("--sample_seed", type=int, default=42, help="seed for the Reference subsample (fixed for all runs)")
    ap.add_argument("--dow", action="store_true",
                    help="add a day-of-week channel and write to <name>-ref-dow / <name>-shift-dow "
                         "(identical windows; for STIGNF with day-of-week)")
    args = ap.parse_args()

    df = pd.read_hdf(args.h5)
    df = df.sort_index()
    if args.end:
        df = df.loc[: pd.Timestamp(args.end) + pd.Timedelta(hours=23, minutes=55)]
    index = df.index
    data = build_features(df, dow=args.dow)
    dtype = day_types(index)

    t, regime, counts = valid_windows(index, dtype)
    ranges, day_ranges, n_days = split_bounds(index)

    part = {name: t[in_split(t, rng)] for name, rng in ranges.items()}
    reg = {name: regime[in_split(t, rng)] for name, rng in ranges.items()}

    shift = {s: part[s][reg[s] == WKDAY] for s in ("train", "val")}
    ref = {s: subsample(part[s], index, len(shift[s]), args.sample_seed + i)
           for i, s in enumerate(("train", "val"))}
    test = {
        "test": part["test"],
        "test_wkday": part["test"][reg["test"] == WKDAY],
        "test_wkend": part["test"][reg["test"] == WKEND],
    }

    test_days = index[part["test"]].normalize().unique()
    holidays_in_range = sorted(d for d in US_FEDERAL_HOLIDAYS
                               if index[0].normalize() <= pd.Timestamp(d) <= index[-1].normalize())
    meta = {
        "source": os.path.abspath(args.h5),
        "time_steps": int(len(index)),
        "first": str(index[0]), "last": str(index[-1]),
        "days": int(n_days), "sensors": int(df.shape[1]),
        "split_days": day_ranges,
        "holidays_pruned": {d: US_FEDERAL_HOLIDAYS[d] for d in holidays_in_range},
        "pruning": counts,
        "weekend_days_in_test": int(sum(d.dayofweek >= 5 for d in test_days)),
        "sample_seed": args.sample_seed,
    }

    for regime_name, trainval in (("ref", ref), ("shift", shift)):
        suffix = "-dow" if args.dow else ""
        out = os.path.join(args.out_root, f"{args.name}-{regime_name}{suffix}")
        os.makedirs(out, exist_ok=True)
        sizes = {}
        for s in ("train", "val"):
            sizes[s] = save_split(os.path.join(out, f"{s}.npz"), data, index, trainval[s])
        for s, tt in test.items():
            sizes[s] = save_split(os.path.join(out, f"{s}.npz"), data, index, tt)
        wkend_share = float(np.isin(trainval["train"], part["train"][reg["train"] == WKEND]).mean())
        m = dict(meta, regime=regime_name, windows={k: int(v[0]) for k, v in sizes.items()},
                 train_weekend_share=round(wkend_share, 4))
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(m, f, indent=2)
        print(f"\n== {out}")
        for k, v in sizes.items():
            print(f"  {k:<11} x {v}")
        print(f"  weekend share of train windows: {wkend_share:.1%}")

    print("\nTime steps:", meta["time_steps"], f"({meta['first']} -> {meta['last']}, {n_days} days)")
    print("Split (days):", day_ranges)
    print("Holidays pruned:", meta["holidays_pruned"] or "none in range")
    print("Pruning:", counts)
    print("Weekend days in test period:", meta["weekend_days_in_test"])


if __name__ == "__main__":
    main()
