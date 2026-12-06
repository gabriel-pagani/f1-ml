import fastf1 as f1
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

f1.Cache.configure(cache_dir=(BASE_DIR / 'cache'))


def main():
    ...


if __name__ == '__main__':
    main()
