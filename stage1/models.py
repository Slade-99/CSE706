from torch import nn

from .layers import conv


def network(kind):
    layers = [conv("regular", 3, 32), nn.BatchNorm2d(32), nn.ReLU()]
    cin = 32
    for cout, stride in [
        (64, 1),
        (128, 2),
        (128, 1),
        (256, 2),
        (256, 1),
        (512, 2),
        (512, 1),
    ]:
        layers.extend(
            [conv(kind, cin, cout, stride=stride), nn.BatchNorm2d(cout), nn.ReLU()]
        )
        cin = cout
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(cin, 10)
    )
