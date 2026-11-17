"""
generate_matched_shift_data.py  (new; replaces generate_shift_data.py for the IJCNN study)
=========================================================================================
Builds the matched weekday-to-weekend distribution-shift datasets described in
Section III.C of the IJCNN draft, plus the size-matched reference condition
proposed in the supervisor notes (item A2).

What it does, step by step:
  1. Cut the series into windows exactly like generate_training_data.py:
     12 input steps + 12 target steps, stride 1 (24 consecutive rows).
  2. Split the windows chronologically 70/10/20 with the same rounding as
     generate_training_data.py, so the test period is identical to the
     standard benchmark's test period.
  3. Label each window by the day type of ALL 24 rows it covers:
        weekday  - every row is Monday to Friday
        weekend  - every row is Saturday or Sunday
        crossing - anything else; these windows are dropped (boundary pruning)
     Optional --holidays dates count as weekend days (or drop their windows).
     Windows are labelled on the original timeline, so no window ever joins a
     Friday to a Monday.
  4. Write two training conditions that share one set of test files:
        S  shifted:   train and validate on weekday windows only
        R  reference: train and validate on a random sample of weekday AND
                      weekend windows, with exactly as many windows as S
     Test files (identical in S and R, all from the chronological test period):
        test.npz          all weekday and weekend windows (no crossing windows)
        test_weekday.npz  weekday windows
        test_weekend.npz  weekend windows

Each folder works with train.py (--data <folder>). Normalisation (util.load_dataset)
uses that folder's training windows only, so in S the weekend test inputs are
scaled with weekday statistics, which is part of the shift being measured.
Evaluate a subset with test.py --test_file <folder>/test_weekend.npz.

Usage
    python generate_matched_shift_data.py --traffic_df_filename data/metr-la.h5 --output_dir data/METR-LA-SHIFT --dow
    python generate_matched_shift_data.py --traffic_df_filename data/pems-bay.h5 --output_dir data/PEMS-BAY-SHIFT --dow \
        --holidays 2017-01-02,2017-01-16,2017-02-20,2017-05-29

--dow adds the day-of-week channel that STIGNF needs; Graph WaveNet ignores it
(train.py passes it only the first --in_dim channels).
--write_standard also writes the ordinary chronological split with every window
(<output_dir>/standard/), identical to generate_training_data.py except for float32.
Arrays are saved as float32 to halve memory and disk use; only the selected
windows are ever held in memory, so PEMS-BAY fits in a few GB of RAM.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def build_features(df, add_dow):
    """(rows, N, C) array: speed, time of day in [0, 1), and optionally day of week (0 = Monday).
    Same formulas as generate_training_data.py."""
    rows, n = df.shape
    feats = [df.values[..., None]]
    time_ind = (df.index.values - df.index.values.astype('datetime64[D]')) / np.timedelta64(1, 'D')
    feats.append(np.tile(time_ind, [1, n, 1]).transpose((2, 1, 0)))
    if add_dow:
        feats.append(np.tile(df.index.dayofweek, [1, n, 1]).transpose((2, 1, 0)))
    return np.concatenate(feats, axis=-1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--traffic_df_filename', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--seq_length_x', type=int, default=12)
    parser.add_argument('--seq_length_y', type=int, default=12)
    parser.add_argument('--dow', action='store_true', help='add the day-of-week channel (needed by STIGNF)')
    parser.add_argument('--holidays', type=str, default='',
                        help='comma-separated YYYY-MM-DD dates to treat as non-working days')
    parser.add_argument('--holiday_mode', type=str, default='weekend', choices=['weekend', 'drop'],
                        help='weekend: holidays count as weekend days; drop: windows touching a holiday are removed')
    parser.add_argument('--seed', type=int, default=42, help='seed for the reference-condition sample')
    parser.add_argument('--write_standard', action='store_true',
                        help='also write <output_dir>/standard/{train,val,test}.npz: the ordinary split with ALL '
                             'windows, the same as generate_training_data.py but float32 (needs far less memory)')
    args = parser.parse_args()

    df = pd.read_hdf(args.traffic_df_filename)
    P, Q = args.seq_length_x, args.seq_length_y
    W = P + Q
    data = build_features(df, args.dow)
    num_samples = data.shape[0] - W + 1          # same count as generate_training_data.py
    starts = np.arange(num_samples)              # window s covers rows s .. s+W-1; inputs s..s+P-1

    # Chronological 70/10/20 split, identical rounding to generate_training_data.py
    num_test = round(num_samples * 0.2)
    num_train = round(num_samples * 0.7)
    num_val = num_samples - num_test - num_train
    period = np.empty(num_samples, dtype=object)
    period[:num_train], period[num_train:num_train + num_val], period[num_train + num_val:] = 'train', 'val', 'test'

    # Day type of every row, then of every window (via cumulative sums over the window)
    dates = df.index.normalize()
    holidays = pd.to_datetime([d for d in args.holidays.split(',') if d.strip()])
    is_holiday = np.asarray(dates.isin(holidays))
    nonworking = np.asarray(df.index.dayofweek >= 5)
    if args.holiday_mode == 'weekend':
        nonworking = nonworking | is_holiday
    cs = np.concatenate([[0], np.cumsum(nonworking)])
    n_nonworking = cs[starts + W] - cs[starts]
    cs_h = np.concatenate([[0], np.cumsum(is_holiday)])
    touches_holiday = (cs_h[starts + W] - cs_h[starts]) > 0
    label = np.where(n_nonworking == 0, 'weekday', np.where(n_nonworking == W, 'weekend', 'crossing'))
    if args.holiday_mode == 'drop':
        label = np.where(touches_holiday, 'holiday', label)

    def idx(per, lab):
        return starts[(period == per) & np.isin(label, lab)]

    rng = np.random.default_rng(args.seed)
    s_train, s_val = idx('train', ['weekday']), idx('val', ['weekday'])
    r_train = np.sort(rng.choice(idx('train', ['weekday', 'weekend']), size=len(s_train), replace=False))
    r_val = np.sort(rng.choice(idx('val', ['weekday', 'weekend']), size=len(s_val), replace=False))
    tests = {'test': idx('test', ['weekday', 'weekend']),
             'test_weekday': idx('test', ['weekday']),
             'test_weekend': idx('test', ['weekend'])}

    x_off = np.arange(-(P - 1), 1).reshape(-1, 1)
    y_off = np.arange(1, Q + 1).reshape(-1, 1)

    def save(folder, name, sel):
        x = data[sel[:, None] + np.arange(P)]          # (S, P, N, C)
        y = data[sel[:, None] + P + np.arange(Q)]      # (S, Q, N, C)
        np.savez_compressed(os.path.join(folder, name + '.npz'), x=x, y=y, x_offsets=x_off, y_offsets=y_off)

    def describe(sel):
        if len(sel) == 0:
            return {'windows': 0}
        days = pd.DatetimeIndex(np.unique(np.concatenate([dates[s:s + W].values for s in sel])))
        return {'windows': int(len(sel)),
                'first_input_step': str(df.index[sel[0]]),
                'last_target_step': str(df.index[sel[-1] + W - 1]),
                'calendar_days_touched': int(len(days)),
                'weekend_days_touched': int((days.dayofweek >= 5).sum())}

    summary = {'source': args.traffic_df_filename, 'P': P, 'Q': Q, 'rows': int(data.shape[0]),
               'num_nodes': int(data.shape[1]), 'channels': int(data.shape[2]),
               'all_windows': int(num_samples),
               'standard_split': {'train': int(num_train), 'val': int(num_val), 'test': int(num_test)},
               'crossing_windows_dropped': {p: int(((period == p) & (label == 'crossing')).sum())
                                            for p in ('train', 'val', 'test')},
               'holidays': [str(h.date()) for h in holidays], 'holiday_mode': args.holiday_mode,
               'conditions': {}}
    for cond, (tr, va) in {'S': (s_train, s_val), 'R': (r_train, r_val)}.items():
        folder = os.path.join(args.output_dir, cond)
        os.makedirs(folder, exist_ok=True)
        save(folder, 'train', tr)
        save(folder, 'val', va)
        for name, sel in tests.items():
            save(folder, name, sel)
        summary['conditions'][cond] = {'train': describe(tr), 'val': describe(va)}
        if cond == 'R':
            summary['conditions'][cond]['train_weekend_share'] = float(np.isin(tr, idx('train', ['weekend'])).mean())
    summary['tests'] = {name: describe(sel) for name, sel in tests.items()}
    if args.write_standard:
        folder = os.path.join(args.output_dir, 'standard')
        os.makedirs(folder, exist_ok=True)
        save(folder, 'train', starts[period == 'train'])
        save(folder, 'val', starts[period == 'val'])
        save(folder, 'test', starts[period == 'test'])
        summary['standard_written'] = folder
    with open(os.path.join(args.output_dir, 'split_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
