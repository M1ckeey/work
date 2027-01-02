"""Run python -m memory.topobev.replay SNAPSHOT OUTPUT from vlnce_baselines."""
import argparse
from .renderer import replay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    parser.add_argument("output")
    args = parser.parse_args()
    replay(args.snapshot).save(args.output)
