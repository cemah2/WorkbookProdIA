"""Contract of build_model, set_backbone_trainable and param_groups (milestone J3)."""

import pytest
import torch
from torchvision.models import resnet18

from trivision.models import build_model, param_groups, set_backbone_trainable


@pytest.fixture
def fake_imagenet_weights(tmp_path):
    """A state_dict shaped like ImageNet's ResNet-18 (1000 classes), without any download."""
    torch.manual_seed(123)
    path = tmp_path / "resnet18-fake.pth"
    torch.save(resnet18(weights=None).state_dict(), path)
    return path


def count(model):
    return sum(p.numel() for p in model.parameters())


def test_trinet_and_resnet18_from_scratch():
    assert count(build_model("trinet", 6)) == 220_254
    model = build_model("resnet18", 6)
    assert (model.fc.in_features, model.fc.out_features) == (512, 6)
    assert model(torch.zeros(2, 3, 48, 64)).shape == (2, 6)


def test_pretrained_weights_are_loaded_and_the_head_replaced(fake_imagenet_weights):
    weights = torch.load(fake_imagenet_weights, weights_only=True)
    model = build_model("resnet18_pretrained", 6, fake_imagenet_weights)
    assert torch.equal(model.conv1.weight, weights["conv1.weight"]), "backbone = the file's weights"
    assert torch.equal(model.layer4[1].bn2.running_mean, weights["layer4.1.bn2.running_mean"])
    assert model.fc.out_features == 6, "a new head with 6 outputs"


@pytest.mark.parametrize("name, path", [("vgg16", None), ("resnet18_pretrained", None)])
def test_bad_requests(name, path):
    with pytest.raises(ValueError):
        build_model(name, 6, path)


@pytest.mark.parametrize("name", ["trinet", "resnet18"])
def test_freeze_everything_but_the_head(name):
    model = build_model(name, 6)
    set_backbone_trainable(model, False)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    head = ["fc.weight", "fc.bias"] if name == "resnet18" else ["8.weight", "8.bias"]
    assert trainable == head
    set_backbone_trainable(model, True)
    assert all(p.requires_grad for p in model.parameters())


def test_param_groups_cover_every_parameter_once():
    model = build_model("resnet18", 6)
    groups = param_groups(model, lr=1e-3, backbone_lr=1e-4)
    assert [g["name"] for g in groups] == ["backbone", "head"]
    assert [g["lr"] for g in groups] == [1e-4, 1e-3]
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    assert [id(p) for p in groups[1]["params"]] == [id(model.fc.weight), id(model.fc.bias)]
    torch.optim.AdamW(groups)  # a valid optimizer definition
