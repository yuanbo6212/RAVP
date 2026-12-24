# UAST tracking runtime

Upstream: [Qin et al., UAST](https://github.com/qinliangql/UAST/tree/1fcf5e0d34fc2cb2a0b7cf66d83374f39adb61bf) at commit `1fcf5e0d34fc2cb2a0b7cf66d83374f39adb61bf`. The runtime files are pinned to this revision. Fetch the checkpoint separately with `python fetch_uast.py` from the simulation directory. The author license is included as [LICENSE](LICENSE). The ResNet module attributes its source to TorchVision. The [TorchVision BSD 3-Clause notice](LICENSE.TORCHVISION) comes from the [upstream TorchVision repository](https://raw.githubusercontent.com/pytorch/vision/v0.10.0/LICENSE).

The released [tracking checkpoint](https://github.com/qinliangql/UAST/blob/1fcf5e0d34fc2cb2a0b7cf66d83374f39adb61bf/UAST/saved/UAST_track/epoch50.pth) is `UAST/saved/UAST_track/epoch50.pth`. It contains 200 state tensors with 11,990,442 tensor entries, including buffers. The file is 48,033,762 bytes and its SHA-256 is `bb8a6a431bebdaea2781ee1b70ca9cfb40537caa654ca3c87ccf202e51d1703b`. The Git blob ID is `360eee6fa099dbbbda45aaf5c417c376b216b318`.

Pass this directory's inner `UAST` directory to the Gazebo adapter as `--author-root`. The experiment used Python 3.12.3, PyTorch 2.4.1+cpu, NumPy 1.26.4, SciPy 1.11.4 and ruamel.yaml 0.17.21. The author tracker and its strict checkpoint load were verified in that frozen CPU environment. The adapter initializes the ResNet from the downloaded checkpoint.

## Verify the checkpoint

Run from this directory. For inspection use an up-to-date PyTorch release that includes the [2.6.0 serialization fix](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6).

```bash
sha256sum -c SHA256SUMS && PYTHONPATH=UAST python - <<'PY_CHECK'
import torch
from policy.uast_network import UASTNetworkTrack

state = torch.load("UAST/saved/UAST_track/epoch50.pth", map_location="cpu", weights_only=True)
assert len(state) == 200 and all(torch.is_tensor(value) for value in state.values())
UASTNetworkTrack().load_state_dict(state, strict=True)
PY_CHECK
```
