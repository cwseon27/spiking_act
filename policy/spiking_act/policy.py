"""ACT assembly with the same raw observation/action and checkpoint contract."""
import torch
from spikingjelly.activation_based import functional

from policy.act.policy import ACTPolicy
from policy.common import masked_l1
from policy.registry import register


@register("policy", "spiking_act")
class SpikingACTPolicy(ACTPolicy):
    def loss_terms(self, batch):
        """Differentiable terms for correctly weighted microbatch accumulation."""
        qpos_n, images = self._prep(batch)
        action_n = self.normalizer.normalize("action", batch["action"].to(qpos_n.device).float())
        is_pad = batch["is_pad"].to(qpos_n.device).bool()
        mu, logvar = self.cvae_encoder(qpos_n, action_n, is_pad)
        # AMP leaves CVAE output in FP16; evaluate Gaussian moments in FP32.
        mu, logvar = mu.float(), logvar.float()
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        pred = self._act(qpos_n, images, z)
        l1 = masked_l1(pred, action_n, is_pad)
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
        return l1, kl

    def forward(self, batch):
        l1, kl = self.loss_terms(batch)
        return {"loss": l1 + self.kl_weight * kl, "l1": l1.detach(), "kl": kl.detach()}

    def reset(self):
        # reset_net(self) would call this Policy.reset again recursively.
        for child in self.children():
            functional.reset_net(child)
