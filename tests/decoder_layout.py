"""Check two- and five-block layouts and optionally load trusted local checkpoints."""
import sys
from pathlib import Path
import os
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
os.chdir(root)

import torch
from npmvslam import config
from npmvslam.networks.config import configure_from_weights


def main():
    cfg = config.load_config('configs/Replica/room0.yaml', 'configs/defaults.yaml')
    assert cfg['model']['decoder_blocks'] == 5 and cfg['model']['decoder_skips'] == [2]
    for n in (2, 5):
        run = config.load_config(f'configs/experiments/room0_{n}block.yaml', 'configs/defaults.yaml')
        net = config.get_model(run).cuda()
        configure_from_weights(cfg, net.state_dict())
        assert cfg['model']['decoder_blocks'] == n
        assert cfg['model']['decoder_skips'] == ([0] if n == 2 else [2])
        for branch in (net.geo_decoder, net.color_decoder):
            assert len(branch.pts_linears) == len(branch.fc_c) == n
            assert branch.embedder.n_output_dims == 32
        print('PASS', n, 'blocks')
    for path in sys.argv[1:]:
        state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)['decoder_state_dict']
        configure_from_weights(cfg, state)
        model = config.get_model(cfg).cuda()
        model.load_state_dict(state, strict=True)
        print('PASS strict load', path, cfg['model']['decoder_blocks'], cfg['model']['decoder_skips'])


if __name__ == '__main__':
    main()
