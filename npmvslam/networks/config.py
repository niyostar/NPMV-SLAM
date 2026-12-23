# Modified for npmvslam. See NOTICE for attribution and changes.
from npmvslam.networks import models


def get_model(cfg):
    """
    Return the network model.

    Args:
        cfg (dict): imported yaml config.

    Returns:
        decoder (nn.module): the network model.
    """

    c_dim = cfg['model']['c_dim']  # feature dimensions
    pos_embedding_method = cfg['model']['pos_embedding_method']
    use_view_direction = cfg['model']['use_view_direction']
    decoder = models.decoder_dict['hashpoint'](
        cfg=cfg, c_dim=c_dim,
        pos_embedding_method=pos_embedding_method, use_view_direction=use_view_direction)
    return decoder


def configure_from_weights(cfg, state):
    """Recover block count and position skip indices for saved HashGrid models."""
    layouts = []
    for branch in ('geo_decoder', 'color_decoder'):
        prefix = branch + '.pts_linears.'
        weights = [state[prefix + str(i) + '.weight'] for i in range(
            sum(k.startswith(prefix) and k.endswith('.weight') for k in state))]
        if not weights:
            raise ValueError('Missing decoder weights for ' + branch)
        hidden, embedding = weights[0].shape
        skips = []
        for i, layer in enumerate(weights[1:]):
            if layer.shape == (hidden, hidden + embedding):
                skips.append(i)
            elif layer.shape != (hidden, hidden):
                raise ValueError(f'Unexpected shape in {branch} block {i + 1}')
        layouts.append((len(weights), skips))
    if layouts[0] != layouts[1]:
        raise ValueError('Expected matching geometry and color decoder layouts')
    blocks, skips = layouts[0]
    cfg['model'].update(decoder_blocks=blocks, decoder_skips=skips)
