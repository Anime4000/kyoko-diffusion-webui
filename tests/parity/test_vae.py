import pytest
import torch

from conftest import randomize, shapes
from kyoko.engine.vae import VAE, VAEConfig

SMALL = VAEConfig(ch=32)


def reference(sgm, c: VAEConfig):
    """sgm AutoencoderKLInferenceWrapper without pytorch_lightning. attn_type falls back to vanilla
    without xformers, and A1111 replaces the forward of that class."""
    dd = dict(double_z=True, z_channels=c.z_channels, resolution=256, in_channels=c.in_channels, out_ch=3, ch=c.ch,
              ch_mult=list(c.ch_mult), num_res_blocks=c.num_res_blocks, attn_resolutions=[], dropout=0.0, attn_type="vanilla")

    class Autoencoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, self.decoder = sgm.model.Encoder(**dd), sgm.model.Decoder(**dd)
            self.quant_conv = torch.nn.Conv2d(2 * c.z_channels, 2 * c.z_channels, 1)
            self.post_quant_conv = torch.nn.Conv2d(c.z_channels, c.z_channels, 1)

        def encode(self, x):
            return sgm.distributions.DiagonalGaussianDistribution(self.quant_conv(self.encoder(x))).sample()

        def decode(self, z):
            return self.decoder(self.post_quant_conv(z))

    return Autoencoder()


@pytest.fixture(scope="module")
def models(sgm):
    theirs = randomize(reference(sgm, SMALL))
    mine = VAE(SMALL).eval()
    mine.load_state_dict(theirs.state_dict())
    return mine, theirs


@pytest.mark.parametrize("size", [(8, 8), (9, 14)])
def test_decode(models, size):
    z = torch.randn(1, 4, *size, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        a, b = (model.decode(z) for model in models)
    assert b.std() > 1e-3
    assert torch.equal(a, b)


@pytest.mark.parametrize("size", [(64, 64), (72, 112)])
def test_encode(models, size):
    mine, theirs = models
    x = torch.rand(1, 3, *size, generator=torch.Generator().manual_seed(1)) * 2 - 1
    with torch.no_grad():
        torch.manual_seed(5)
        b = theirs.encode(x)
        torch.manual_seed(5)
        a = mine.encode(x, torch.randn(b.shape))
    assert b.std() > 1e-3
    assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_decode_gpu(models, dtype):
    z = torch.randn(1, 4, 16, 16, generator=torch.Generator().manual_seed(1)).to("cuda", dtype)
    outputs = []
    for model in models:
        model.to("cuda", dtype)
        with torch.no_grad():
            outputs.append(model.decode(z))
        model.float().cpu()
    assert torch.equal(*outputs)


def test_full_config(sgm):
    with torch.device("meta"):
        mine, theirs = shapes(VAE()), shapes(reference(sgm, VAEConfig()))
    assert len(mine) == 248
    assert mine == theirs
