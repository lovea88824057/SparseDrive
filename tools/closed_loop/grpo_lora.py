"""V3-C. Rank-two lateral LoRA on the final SparseDrive regression projection."""
import torch
from torch.distributions import Normal
from grpo_head import TRAIN, config, export, score
from suv_demo import build_policy, rollout, save


class LateralLoRA:
    def __init__(self, model, seed):
        name, branch = [(n, m) for n, m in model.named_modules()
                        if n.endswith('plan_reg_branch')][-1]
        self.name = name + '.' + str(len(branch)-1) + '.weight'
        self.weight = branch[-1].weight
        self.reference = self.weight.detach().clone()
        assert self.reference.shape[0] == 12
        self.rng = torch.Generator().manual_seed(seed)
        d = self.weight.size(1)
        self.A = torch.nn.Parameter((torch.randn(2, d, generator=self.rng)/d**.5).cuda())
        self.B = torch.nn.Parameter(torch.zeros(6, 2, device='cuda'))
        self.sigma = .035
        self.data = []
        self.hook = branch[-1].register_forward_hook(self.explore)

    def explore(self, layer, inputs, output):
        self.index += 1
        if not 4 <= self.index < 12:
            return
        x = inputs[0].detach().float().reshape(3, 6, -1)[2].clone()
        noise = self.sigma * torch.randn(6, 6, generator=self.rng).cuda()
        self.data.append((x, noise))
        out = output.clone().reshape(3, 6, 12)
        out[2, :, ::2] += noise.to(output.dtype)
        return out.reshape_as(output)

    def update(self, stats, opt):
        rewards = self.weight.new_tensor([r['reward'] for r in stats])
        adv = (rewards-rewards.mean())/(rewards.std(unbiased=False)+1e-6)
        x, noise = [torch.stack(t) for t in zip(*self.data)]
        assert len(x) == 8 * len(stats)
        self.data.clear()
        old = (x @ (self.B @ self.A).T).detach()
        action = old + noise
        logp = Normal(old, self.sigma).log_prob(action).sum((1, 2))
        a = adv.repeat_interleave(8)
        for epoch in range(4):
            mean = x @ (self.B @ self.A).T
            ratio = (Normal(mean, self.sigma).log_prob(action).sum((1, 2))-logp).exp()
            if epoch == 0:
                torch.testing.assert_close(ratio, torch.ones_like(ratio))
            kl = .5*(mean/self.sigma).square().sum((1,2)).mean()
            loss = -torch.minimum(ratio*a, ratio.clamp(.8, 1.2)*a).mean() + .015*kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([self.A,self.B], 5., error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            delta = self.B @ self.A
            self.weight[::2].copy_(self.reference[::2] + delta)
            assert torch.equal(self.weight[1::2], self.reference[1::2])
            effect = x @ delta.T
            return dict(returns=rewards.tolist(), advantage=adv.tolist(), loss=loss.item(),
                        kl=(.5*(effect/self.sigma).square().sum((1,2)).mean()).item(),
                        change=delta.norm().item(), mean=effect.mean((0,1)).tolist(),
                        mode_std=effect.std(1).mean().item(), rank=int(torch.linalg.matrix_rank(delta)))


def train(root, args, work, worker, catalog, seed):
    model = build_policy(args, work).requires_grad_(False)
    sampler = LateralLoRA(model, seed)
    opt = torch.optim.Adam([sampler.A, sampler.B], lr=.0015)
    history = []
    for i, case in enumerate(TRAIN):
        stats = []
        for j in range(6):
            sampler.index = -1
            rows = rollout(worker, model, config(case), catalog, root/'train'/f'{i}_{j}',
                           'policy', 8, False, images=False)
            assert sampler.index == 12
            stats.append(score(rows))
        update = sampler.update(stats, opt)
        history.append(dict(case=case, stats=stats, **update))
        save(root/'training.json', history)
        torch.save(dict(A=sampler.A.detach().cpu(), B=sampler.B.detach().cpu(),
                        key=sampler.name, seed=seed), root/'adapter.pt')
        print('UPDATE', i, case, update, flush=True)
    paths = (args.checkpoint, root/'sparsedrive_stage2_grpo_lora.pth')
    return paths, export(model, sampler, paths)
