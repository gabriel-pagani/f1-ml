import fastf1 as f1
import pandas as pd
import sys
import time

from datetime import date
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def main():
    print(f1.get_event_schedule(2026).to_csv(BASE_DIR / 'data'))


if __name__ == '__main__':
    main()
