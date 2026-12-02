"""Build paper snapshots from check-ins already aligned to benchmark POI IDs."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import pickle

import numpy as np

from protocol_utils import save_json


WINDOW = 8
DATES = ('2012-08-01', '2012-11-01')
CUTOFFS = tuple(int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp()) for date in DATES)


def aligned_events(path):
    with np.load(path, allow_pickle=False) as data:
        num_pois = len(data['poi_time_hist'])
        parts = [(data[f'{part}_ts'], data[f'{part}_poi'], data[f'{part}_time_mask'].astype(bool))
                 for part in ('tr', 'te')]
        rows = [sorted({(int(time), int(poi)) for ts, ids, mask in parts
                        for time, poi in zip(ts[u, mask[u]], ids[u, mask[u]])})
                for u in range(len(parts[0][0]))]
    if any(not 0 <= poi < num_pois or timestamp <= 0 for row in rows for timestamp, poi in row):
        raise ValueError('Every valid aligned event needs a positive UTC timestamp and an in-catalog POI ID.')
    times = np.sort([time for row in rows for time, _ in row])
    return rows, times, num_pois


def split_sessions(events):
    sessions = []
    for position, (time, poi) in enumerate(events):
        if not position or time - events[position - 1][0] > 86400:
            sessions.append([])
        sessions[-1].append(poi)
    return sessions


def make_snapshot(timelines, cutoff, stop):
    sessions, labels, eligible, novel, ledger = {}, {}, [], [], []
    for user, events in enumerate(timelines):
        before = [event for event in events if event[0] < cutoff]
        after = [event for event in events if cutoff <= event[0] < stop]
        sessions[user] = split_sessions(before[-WINDOW:])
        labels[user] = before[-1][1]
        if after and (len(after) == 1 or after[0][0] < after[1][0]):
            target_time, target = after[0]
            labels[user] = target
            eligible.append(user)
            novel.append(target not in {poi for _, poi in before})
            ledger.append([user, before[-1][0], target_time])
    return [sessions, labels], {'query_users': eligible, 'history_unseen': novel, 'times': ledger}


def prepare(city, alignment, out, reference):
    rows, times, num_pois = aligned_events(alignment)
    first, second = CUTOFFS
    if city == 'CA':
        _, reference_times, _ = aligned_events(reference)
        fractions = np.searchsorted(reference_times, CUTOFFS) / len(reference_times)
        first, second = (int(times[round(fraction * (len(times) - 1))]) for fraction in fractions)
    timelines, original_users, sessions, labels = [], [], {}, {}
    for original_id, events in enumerate(rows):
        before = [event for event in events if event[0] < first]
        if len(before) >= 3 and before[-2][0] < before[-1][0]:
            user = len(timelines)
            sessions[user] = split_sessions(before[:-1])
            labels[user] = before[-1][1]
            timelines.append(events)
            original_users.append(original_id)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'train.pkl').open('wb') as file:
        pickle.dump([sessions, labels], file, protocol=4)
    for part, start, stop in (('validation', first, second), ('test', second, float('inf'))):
        snapshot, queries = make_snapshot(timelines, start, stop)
        with (out / f'{part}.pkl').open('wb') as file:
            pickle.dump(snapshot, file, protocol=4)
        save_json(out / f'{part}_queries.json', queries)
    save_json(out / 'split_metadata.json', {'city': city, 'cutoff_seconds_utc': [first, second],
                                           'num_pois': num_pois, 'original_users': original_users})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', required=True, choices=('NYC', 'TKY', 'CA'))
    parser.add_argument('--alignment', required=True, type=Path)
    parser.add_argument('--tky-alignment', type=Path, help='Reference used to set CA cutoffs')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.city == 'CA' and args.tky_alignment is None:
        parser.error('--tky-alignment is required for CA')
    prepare(args.city, args.alignment, args.out, args.tky_alignment)


if __name__ == '__main__':
    main()
