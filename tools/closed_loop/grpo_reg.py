"""Train six native lateral increment biases, with correlated pre-decoder exploration."""
import torch
from torch.distributions import MultivariateNormal, kl_divergence
from grpo_head import TRAIN, config, export, score
from suv_demo import rollout, save


class RegressionSampler:
    def __init__(self, model, seed):
        branches = [(k, m) for k, m in model.named_modules() if k.endswith('plan_reg_branch')]
        name, branch = branches[-1]
        layer = branch[-1]
        self.name = name + '.' + str(len(branch)-1) + '.bias'
        self.weight = layer.bias
        assert self.weight.shape == (12,) and self.weight.dtype == torch.float32
        self.reference = self.weight.detach().clone()
        self.weight.requires_grad_(True)
        self.hook = layer.register_forward_hook(self.explore)
        self.rng = torch.Generator().manual_seed(seed)
        k = torch.arange(6)
        self.L = torch.linalg.cholesky(.045**2 * .75**(k[:, None]-k[None]).abs()).cuda()
        self.samples = []
        print('TRAINABLE', self.name, 'even indices', flush=True)

    def explore(self, layer, args, output):
        self.index += 1
        if not 4 <= self.index < 12:  # Four warmups; no action at terminal image.
            return output
        noise = self.L @ torch.randn(6, generator=self.rng).cuda()
        self.samples.append(self.weight.detach()[::2].clone() + noise)
        modified = output.clone().reshape(3, 6, 12)
        modified[2, :, ::2] += noise.to(output.dtype)
        return modified.reshape_as(output)

    def update(self, stats, optimizer):
        rewards = torch.tensor([s['reward'] for s in stats], device='cuda')
        adv = (rewards-rewards.mean()) / (rewards.std(unbiased=False)+1e-6)
        actions = torch.stack(self.samples)
        assert actions.shape == (len(stats)*8, 6)
        self.samples.clear()
        old = self.weight.detach().clone()
        reference = MultivariateNormal(self.reference[::2], scale_tril=self.L)
        old_lp = MultivariateNormal(old[::2], scale_tril=self.L).log_prob(actions)
        a = adv.repeat_interleave(8)
        for epoch in range(4):
            policy = MultivariateNormal(self.weight[::2], scale_tril=self.L)
            ratio = (policy.log_prob(actions)-old_lp).exp()
            if epoch == 0:
                torch.testing.assert_close(ratio, torch.ones_like(ratio))
            loss = -torch.minimum(ratio*a, ratio.clamp(.8, 1.2)*a).mean()
            loss += .015 * kl_divergence(policy, reference)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([self.weight], 5., error_if_nonfinite=True)
            optimizer.step()
        assert torch.equal(self.weight[1::2], self.reference[1::2])
        return dict(returns=rewards.tolist(), advantage=adv.tolist(), loss=loss.item(),
                    kl=kl_divergence(policy, reference).item(), actions=actions.tolist(),
                    change=(self.weight-self.reference)[::2].tolist())


def train(root, args, work, worker, catalog, seed):
    from suv_demo import build_policy
    model = build_policy(args, work).requires_grad_(False)
    sampler = RegressionSampler(model, seed)
    optimizer = torch.optim.Adam([sampler.weight], lr=.004)
    history = []
    for i, case in enumerate(TRAIN):
        stats = []
        for j in range(6):
            sampler.index = -1
            folder = root / 'train' / f'{i}_{j}'
            rows = rollout(worker, model, config(case), catalog, folder, 'policy', 8,
                           False, images=False)
            assert sampler.index == 12
            stats.append(score(rows))
        update = sampler.update(stats, optimizer)
        history.append(dict(case=case, stats=stats, **update))
        save(root / 'training.json', history)
        print('UPDATE', i, case, update['change'], update['kl'], flush=True)
    path = (args.checkpoint, root / 'sparsedrive_stage2_grpo_reg.pth')
    key = export(model, sampler, path)
    return path, key
