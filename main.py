import fastf1 as f1
import pandas as pd
import sys
import time

from datetime import date
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

f1.Cache.configure(cache_dir=(BASE_DIR / 'cache'))
# f1.Cache.offline_mode(True)


def main():
    event_schedule = f1.get_event_schedule(
        year=2026,
        include_testing=False
    )

    event_schedule.to_sql(
        name='event_schedule',
        con='sqlite:///data/event_schedule.sqlite',
        if_exists='replace',
        index=False
    )


if __name__ == '__main__':
    main()
