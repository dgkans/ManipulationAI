"""Policy definitions and the rollout adapter. ACT is LeRobot's ACTPolicy; the one-step baseline is original.

Both use the same ImageNet ResNet18 initialisation, inputs, normalisation and action space.
"""
import torch
import torch.nn.functional as F
import torchvision
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from torch import nn
from torchvision.ops.misc import FrozenBatchNorm2d

from .data import IMG

STATE, ACTION = "observation.state", "action"


def act_config(p, hw, device):
    return ACTConfig(
        input_features={IMG: PolicyFeature(type=FeatureType.VISUAL, shape=(3, *hw)),
                        STATE: PolicyFeature(type=FeatureType.STATE, shape=(8,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(8,))},
        device=device, chunk_size=p["chunk"], n_action_steps=p["prefix"], dim_model=p["dim_model"],
        n_heads=p["n_heads"], dim_feedforward=p["dim_ff"], n_encoder_layers=p["enc_layers"],
        n_vae_encoder_layers=p["vae_layers"], kl_weight=p["kl_weight"], dropout=p["dropout"],
        pretrained_backbone_weights=p["pretrained"], optimizer_lr=p["lr"], optimizer_lr_backbone=p["lr_backbone"],
        push_to_hub=False)


class BCPolicy(nn.Module):
    """One-step behavior cloning: ResNet18 features, spatial softmax keypoints, proprioception, MLP -> one action."""

    def __init__(self, p):
        super().__init__()
        self.blind = p["kind"] == "state_only"
        if not self.blind:
            net = torchvision.models.resnet18(weights=p["pretrained"], norm_layer=FrozenBatchNorm2d)
            self.backbone = nn.Sequential(*list(net.children())[:-2])
            self.reduce = nn.Conv2d(512, 64, 1)
        self.head = nn.Sequential(nn.Linear(8 + (0 if self.blind else 128 + 512), p["hidden"]), nn.ReLU(),
                                  nn.Dropout(p["dropout"]), nn.Linear(p["hidden"], p["hidden"]), nn.ReLU(),
                                  nn.Dropout(p["dropout"]), nn.Linear(p["hidden"], 8))

    def predict(self, batch):
        x = batch[STATE]
        if not self.blind:
            f = self.backbone(batch[IMG])
            k = self.reduce(f)
            b, c, h, w = k.shape
            a = k.flatten(2).float().softmax(-1).view(b, c, h, w)
            ys, xs = (torch.linspace(-1, 1, n, device=k.device) for n in (h, w))
            x = torch.cat([x, (a.sum(2) * xs).sum(-1), (a.sum(3) * ys).sum(-1), f.mean((2, 3))], -1)
        return self.head(x)

    def forward(self, batch):
        loss = F.l1_loss(self.predict(batch), batch[ACTION][:, 0])
        return loss, {"l1_loss": loss.item()}

    @torch.no_grad()
    def select_action(self, batch):
        self.eval()
        return self.predict(batch)

    def reset(self):
        pass

    def get_optim_params(self, lr_backbone):
        back = [] if self.blind else list(self.backbone.parameters())
        ids = {id(q) for q in back}
        groups = [{"params": [q for q in self.parameters() if id(q) not in ids]}]
        return groups + ([{"params": back, "lr": lr_backbone}] if back else [])


def build(p, hw, stats, device):
    """-> (policy, preprocessor, postprocessor). Every policy uses LeRobot's ACT processor pipelines."""
    cfg = act_config(p, hw, device)
    pre, post = make_act_pre_post_processors(cfg, stats)
    policy = ACTPolicy(cfg) if p["kind"] == "act" else BCPolicy(p)
    return policy.to(device), pre, post


def load_checkpoint(path, device="cuda", **override):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    p = {**ck["policy"], "pretrained": None, **override}
    policy, pre, post = build(p, ck["hw"], ck["stats"], device)
    policy.load_state_dict(ck["model"])
    policy.eval()
    return policy, pre, post, ck


class PolicyRunner:
    """Closed-loop adapter: raw observation dict -> one 8-D command. Sees only the image and proprioception."""

    def __init__(self, path, device="cuda", image_mode="normal", **override):
        self.policy, self.pre, self.post, self.ck = load_checkpoint(path, device, **override)
        self.hw, self.device, self.image_mode, self.bank = tuple(self.ck["hw"]), device, image_mode, None
        self.chunk = self.ck["policy"]["kind"] == "act"

    def reset(self, ep=None):
        self.policy.reset()

    def batch(self, obs):
        for k in ("image", "state"):
            if obs.get(k) is None:
                raise ValueError(f"missing observation: {k}")
        img = obs["image"]
        if img.shape != (*self.hw, 3) or img.dtype.name != "uint8":
            raise ValueError(f"bad image {img.shape} {img.dtype}")
        if self.image_mode == "blank":
            img = img * 0
        elif self.image_mode == "swapped":  # start frame of a different layout, set by the caller
            img = img if self.bank is None else self.bank  # None only during warm-up
        x = torch.from_numpy(img.copy()).permute(2, 0, 1).to(self.device).float() / 255
        return self.pre({IMG: x, STATE: torch.from_numpy(obs["state"].copy())})

    def act(self, obs):
        a = self.post(self.policy.select_action(self.batch(obs)))[0].double().numpy()
        if not (abs(a) < 1e6).all():
            raise ValueError("policy produced a non-finite action")
        return a

    def queries_policy(self):
        """True if the next act() runs the network rather than reading ACT's action queue."""
        return not self.chunk or len(self.policy._action_queue) == 0

    def act_chunk(self, obs, n):
        """First n actions of a fresh prediction (n, 8); used by the ROS adapter."""
        b = self.batch(obs)
        c = self.policy.predict_action_chunk(b)[0] if self.chunk else self.policy.select_action(b)
        return torch.stack([self.post(a[None])[0] for a in c[:n]]).double().numpy()
