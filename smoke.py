import torch
from gsplat import rasterization

print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))

N, d = 1000, "cuda"
means = (torch.rand(N, 3, device=d) - 0.5) * 2 + torch.tensor([0., 0., 5.], device=d)
means.requires_grad_()
quats = torch.tensor([1., 0., 0., 0.], device=d).repeat(N, 1)
scales = torch.full((N, 3), 0.05, device=d)
opacities = torch.full((N,), 0.5, device=d)
colors = torch.rand(N, 3, device=d)
viewmats = torch.eye(4, device=d)[None]
Ks = torch.tensor([[[300., 0., 128.], [0., 300., 128.], [0., 0., 1.]]], device=d)

img, _, _ = rasterization(means, quats, scales, opacities, colors, viewmats, Ks, 256, 256)
img.mean().backward()
print("OK", tuple(img.shape), f"peak {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")