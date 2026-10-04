"""Same-seed local sprint, with scores preceding cloud publication."""
import torch
from run_modern_family import run
if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run('all',prefix='family64_no_corum_')
