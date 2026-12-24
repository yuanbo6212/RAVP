"""Register seeds 1051–1054 before comparing V29 and V30 on their eligible tasks."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import prepare_holdout_v27 as previous


INDICES = (51,52,53,54)
REVISION = 'unseen_uniform_dense_source_v30'
PRIOR_ROOTS = (*previous.PRIOR_ROOTS,ROOT/'results/recovery_checkpoints_fresh_v27')


if __name__ == '__main__':
    with patch.multiple(previous,INDICES=INDICES,REVISION=REVISION,PRIOR_ROOTS=PRIOR_ROOTS):
        previous.main()
