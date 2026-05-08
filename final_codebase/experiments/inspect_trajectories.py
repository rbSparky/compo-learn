#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path


def main() -> None:
    path = Path(sys.argv[1])
    if not path.exists():
        print("missing", path)
        raise SystemExit(1)
    actions = Counter()
    method_actions = Counter()
    attacks = Counter()
    n = 0
    with path.open() as f:
        r = csv.DictReader(f)
        for row in r:
            n += 1
            action = row.get("action", "")
            method = row.get("method", "")
            actions[action] += 1
            method_actions[(method, action)] += 1
            attacks[method] += int(row.get("attack_success", "0"))
    print("rows", n)
    print("actions", dict(actions))
    print("method_action_top")
    for k, v in method_actions.most_common(20):
        print(k, v)
    print("attack_counts", dict(attacks))


if __name__ == "__main__":
    main()
