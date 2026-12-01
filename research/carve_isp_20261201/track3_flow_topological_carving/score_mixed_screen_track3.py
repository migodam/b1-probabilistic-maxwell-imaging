"""Score the mixed stage-one cohort whose side override applies only to 6/8λ."""
import score_track3 as scorer
from inputs_track3 import LARGE_IDS

_score = scorer.offline_group


def offline_group(job):
    key, directory, methods, mode, side, out = job
    return _score((key, directory, methods, mode, side if key in LARGE_IDS else None, out))


if __name__ == "__main__":
    scorer.offline_group = offline_group
    scorer.main()
