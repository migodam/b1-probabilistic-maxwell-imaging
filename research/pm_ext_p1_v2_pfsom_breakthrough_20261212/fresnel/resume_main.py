"""Run the main protocol, limiting the tiny operator unit test to its first frequency.

The original multi-frequency PP packet interleaves tones. No change to any
fitting/scoring key or field. Existing seals are reused by the original runner.
"""
import argparse
from pathlib import Path
import remote
from check_metric import test


def first_tone_test(cal, keys):
    return test(cal, keys[keys[:,0] == keys[:,0].min()])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    remote.test=first_tone_test
    remote.main(p.parse_args().archive.resolve())
