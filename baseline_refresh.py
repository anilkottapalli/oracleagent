from __future__ import annotations

import argparse
import json
import time

from tools import baseline_data_generator


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh Oracle ERP baseline data into ChromaDB.")
    parser.add_argument("--module", default="all", help="Module to refresh: all, AP, PO, GL, CM, FA, or BIP")
    parser.add_argument("--interval-minutes", type=int, default=0, help="Repeat refresh on an interval; 0 means run once")
    args = parser.parse_args()

    while True:
        result = baseline_data_generator(module=args.module)
        print(json.dumps(result, indent=2))
        if args.interval_minutes <= 0:
            return
        time.sleep(args.interval_minutes * 60)


if __name__ == "__main__":
    main()
