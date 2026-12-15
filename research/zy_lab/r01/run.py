"""Rebuild the R01 report tables and chart from authorized private inputs."""
import argparse
from pathlib import Path

import pandas as pd

from curves import collect
from outputs import finish
from study import run
from triplets import triplets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'cache', 'treasury_db', 'private', 'summary'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    if args.private.resolve().is_relative_to(repo):
        parser.error('Keep private results outside the checkout')
    args.private.mkdir(parents=True, exist_ok=True)
    args.summary.mkdir(parents=True, exist_ok=True)
    collect(args.cache, args.treasury_db, args.private)
    observations = run(args.archive, args.cache, args.private)
    finish(args.private, args.cache, args.summary)
    result = triplets(observations, pd.read_csv(args.private / 'curves.csv'))
    result.to_csv(args.summary / 'triplets.csv', index=False)


if __name__ == '__main__':
    main()
