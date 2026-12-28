import pytest
import torch

from conftest import randomize, shapes
from kyoko.engine.unet import UNet, UNetConfig

SMALL = UNetConfig(model_channels=32, transformer_depth=(1, 1, 2), num_head_channels=16, context_dim=48, adm_in_channels=40)


def reference(sgm, c: UNetConfig):
    """Values not in UNetConfig are from sgm configs/inference/sd_xl_base.yaml."""
    return sgm.openaimodel.UNetModel(
        in_channels=c.in_channels, out_channels=c.out_channels, model_channels=c.model_channels,
        channel_mult=list(c.channel_mult), num_res_blocks=c.num_res_blocks,
        attention_resolutions=list(c.attention_resolutions), transformer_depth=list(c.transformer_depth),
        num_head_channels=c.num_head_channels, context_dim=c.context_dim, adm_in_channels=c.adm_in_channels,
        num_classes="sequential", use_checkpoint=False, use_spatial_transformer=True,
        use_linear_in_transformer=True, spatial_transformer_attn_type="softmax-xformers", legacy=False)


def inputs(size, dtype=torch.float32, device="cpu"):
    g = torch.Generator().manual_seed(1)
    values = (torch.randn(2, 4, *size, generator=g), torch.tensor([999.0, 261.374]),
              torch.randn(2, 77, SMALL.context_dim, generator=g), torch.randn(2, SMALL.adm_in_channels, generator=g))
    return [v.to(device, dtype) for v in values]


@pytest.fixture(scope="module")
def models(sgm):
    theirs = randomize(reference(sgm, SMALL))
    mine = UNet(SMALL).eval()
    mine.load_state_dict(theirs.state_dict())
    return mine, theirs


# The last sizes are multiples of 8 pixels but not of 32, and need the resize before a skip connection.
@pytest.mark.parametrize("size", [(16, 16), (24, 16), (17, 16), (15, 21)])
def test_forward(models, size):
    mine, theirs = models
    with torch.no_grad():
        a, b = (model(*inputs(size)) for model in (mine, theirs))
    assert b.std() > 1e-3
    assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_forward_gpu(sgm, models, monkeypatch):
    """float16 under autocast, as A1111 runs it."""
    original = sgm.openaimodel.timestep_embedding
    monkeypatch.setattr(sgm.openaimodel, "timestep_embedding", lambda *args, **kw: original(*args, **kw).to(torch.float16))
    outputs = []
    for model in models:
        model.half().cuda()
        with torch.no_grad(), torch.autocast("cuda"):
            outputs.append(model(*inputs((16, 24), torch.float16, "cuda")))
        model.float().cpu()
    assert outputs[0].dtype == outputs[1].dtype == torch.float16
    assert torch.equal(*outputs)


def test_full_config(sgm):
    with torch.device("meta"):
        mine, theirs = shapes(UNet()), shapes(reference(sgm, UNetConfig()))
    assert len(mine) == 1680
    assert mine == theirs
