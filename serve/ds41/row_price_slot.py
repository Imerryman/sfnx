"""Score a complete there-and-back lab against today's two passes."""
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean
import re
import sys

ARMS = ("today", "29-ms", "11-ms", "conf-0.6")
PRICES = "FNX_DS41_BATCH_VERIFY_MS="
KEYS = (
    "-",
    PRICES + "29:31.03:33.06:35.09:37.12:39.15:41.18:43.21:45.24:47.27:49.30:51.33:53.36:55.39:57.42:59.45",
    PRICES + "11:12.6:14.2:15.8:17.4:19:20.6:22.2:23.8:25.4:27:28.6:30.2:31.8:33.4:35",
    "FNX_BLOCK_CONF=0.6",
)


def verdict(path):
    rounds = defaultdict(list)
    text = path.read_text()
    for match in re.finditer(r"^arms pass (\d+) \S+ (\d+) (\d+) (\d+) (\S+) ms=(\S+) got=(\S+) ", text, re.M):
        round_id, lanes, words, index = map(int, match.groups()[:4])
        arm, raw_ms, raw_got = match.groups()[4:]
        ms = list(map(float, raw_ms.split(",")))
        got = list(map(int, raw_got.split(",")))
        if len(ms) != lanes or len(got) != lanes or any(n < words for n in got) or any(not isfinite(t) or t <= 0 for t in ms):
            raise ValueError(f"invalid timing in round {round_id} pass {index}")
        rounds[round_id].append((index, lanes, words, arm, mean(t / n for t, n in zip(ms, got))))
    if not rounds or not re.search(rf"^arms: {len(rounds)} rounds of 8 passes, all of their text$", text, re.M):
        raise ValueError("incomplete arms run")
    groups = defaultdict(list)
    for round_id, rows in sorted(rounds.items()):
        lanes, words = rows[0][1:3]
        order = [(i + round_id) % 4 for i in range(4)]
        order += order[::-1]
        if [row[:4] for row in rows] != [(i, lanes, words, KEYS[arm]) for i, arm in enumerate(order)]:
            raise ValueError(f"wrong pass order or missing data in round {round_id}")
        values = {arm: [row[-1] for row in rows if row[3] == KEYS[arm]] for arm in range(4)}
        groups[lanes].append((words, values))
    if set(groups) != {2, 4, 6}:
        raise ValueError("expected rounds at 2, 4 and 6 streams")

    changes = {}
    noisy = False
    for lanes in (2, 4, 6):
        rows = groups[lanes]
        first, second = (sum(words * values[0][i] for words, values in rows) for i in range(2))
        drift = abs(first - second) / mean((first, second))
        noisy |= drift > 0.005
        base = mean((first, second))
        change = [sum(words * mean(values[arm]) for words, values in rows) / base - 1 for arm in range(4)]
        changes[lanes] = change
        print(f"{lanes} streams, {len(rows)} rounds, Today drift {drift:.3%}: " +
              ", ".join(f"{name} {delta:+.3%}" for name, delta in zip(ARMS, change)))
    if noisy:
        print("KEEP today: inconclusive, Today drift exceeded 0.5%")
        return
    passing = [i for i in range(1, 4) if min(changes[n][i] for n in (4, 6)) <= -0.022
               and max(changes[n][i] for n in (2, 4, 6)) <= 0.005]
    if passing:
        winner = min(passing, key=lambda i: mean(changes[n][i] for n in (4, 6)))
        print("SERVE " + KEYS[winner].replace(":", ","))
    else:
        print("KEEP today: no arm met the time limits")


if __name__ == "__main__":
    try:
        verdict(Path(sys.argv[1]))
    except (ValueError, OSError) as error:
        sys.exit(f"KEEP today: {error}")
