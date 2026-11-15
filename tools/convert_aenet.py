"""Convert the published AENet checkpoint of CelebA-Spoof to ONNX so that OpenCV can run it.

The checkpoint (`ckpt_iter.pth.tar`) is the one released by the CelebA-Spoof authors with their intra-dataset
test code (https://github.com/Davidzhangyuanhan/CelebA-Spoof, non-commercial research and education only). Nothing
is trained here: the weights are copied unchanged. Only the live / spoof classifier of the network is kept; the
auxiliary heads (attributes, spoof type, illumination, depth and reflection maps) are used in training only.

Needs PyTorch and onnx, which the application itself does not need. Run it in a separate environment:

    python tools/convert_aenet.py path/to/ckpt_iter.pth.tar biolock/models/antispoof_aenet.onnx

Input of the ONNX file: 1 x 3 x 224 x 224, RGB, values 0..1. Output: two logits (live, spoof).
"""
import hashlib
import sys

import numpy as np
import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, inp, out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(inp, out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out, out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out)
        self.downsample = None
        if stride != 1 or inp != out:
            self.downsample = nn.Sequential(nn.Conv2d(inp, out, 1, stride, bias=False), nn.BatchNorm2d(out))

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.relu(y + (x if self.downsample is None else self.downsample(x)))


class AENetLive(nn.Module):
    """ResNet-18 trunk of AENet with its live / spoof classifier."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = nn.Sequential(Block(64, 64), Block(64, 64))
        self.layer2 = nn.Sequential(Block(64, 128, 2), Block(128, 128))
        self.layer3 = nn.Sequential(Block(128, 256, 2), Block(256, 256))
        self.layer4 = nn.Sequential(Block(256, 512, 2), Block(512, 512))
        self.avgpool = nn.AvgPool2d(7, stride=1)
        self.fc_live = nn.Linear(512, 2)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc_live(self.avgpool(x).flatten(1))


def main():
    src, dst = sys.argv[1], sys.argv[2]
    ck = torch.load(src, map_location='cpu', weights_only=True)     # tensors only, no code from the file
    state = {k.replace('module.', ''): v for k, v in ck['state_dict'].items()}
    net = AENetLive()
    own = net.state_dict()
    # checkpoints of old PyTorch versions have no batch-norm step counters; inference does not use them
    missing = [k for k in own if k not in state and not k.endswith('num_batches_tracked')]
    if missing:
        raise SystemExit(f'the checkpoint lacks {len(missing)} tensors, e.g. {missing[:3]}')
    net.load_state_dict({k: state[k] if k in state else own[k] for k in own}, strict=True)
    net.eval()
    x = torch.rand(1, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    torch.onnx.export(net, x, dst, input_names=['image'], output_names=['logits'], opset_version=12,
                      dynamic_axes={'image': {0: 'n'}, 'logits': {0: 'n'}}, dynamo=False)
    with torch.no_grad():
        ref = net(x).numpy()
    np.savez(dst + '.check.npz', x=x.numpy(), y=ref)
    with open(dst, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    print(f'{len(own)} tensors copied, {sum(v.numel() for v in own.values())} values')
    print(f'reference output {ref.ravel()}  sha256 {digest}')


if __name__ == '__main__':
    main()
