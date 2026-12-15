"""Small longitudinal SimWAM ablation. Gaussian exploration of native velocity-head bias."""
import argparse
import sys
from pathlib import Path
import torch
from torch.distributions import Normal
from simwam_loop import episode
from grpo_head import TRAIN, TEST
from suv_demo import save, make_parser, GaussianWorker


def train(root, model, worker, catalog, predict):
    layer = model.action_expert.head
    ref = layer.bias.detach().clone()
    assert ref.shape == (3,)
    mu = torch.nn.Parameter(ref[0].float().clone())
    opt = torch.optim.Adam([mu],lr=.0015)
    sigma = .012
    gen = torch.Generator().manual_seed(42)
    samples = []
    history = []

    def explore(_, inputs, output):
        a = mu.detach()+sigma*torch.randn((),generator=gen).cuda()
        samples.append(a)
        result = output.clone()
        result[...,0] += (a-layer.bias[0].float()).to(result.dtype)
        return result

    def policy(rgb,state,active):
        if not active:
            return predict(rgb,state,active)
        hook = layer.register_forward_hook(explore)
        try:
            return predict(rgb,state,active)
        finally:
            hook.remove()

    for i,case in enumerate(TRAIN):
        stats = [episode(worker,catalog,policy,case,root/'train'/f'{i}_{j}',images=False) for j in range(6)]
        # Additional risk weight for training only. The evaluation always uses the shared score.
        ret = torch.tensor([s['reward']-4*s['risk']-max(0.,3.-s['ttc']) for s in stats],device='cuda')
        adv = (ret-ret.mean())/(ret.std(unbiased=False)+1.e-6)
        actions = torch.stack(samples)
        assert actions.shape == (6*8*2,)
        samples.clear()
        old = Normal(layer.bias[0].float().clone(),sigma).log_prob(actions)
        a = adv.repeat_interleave(16)
        for epoch in range(4):
            ratio = (Normal(mu,sigma).log_prob(actions)-old).exp()
            if epoch == 0:
                torch.testing.assert_close(ratio,torch.ones_like(ratio))
            kl = .5*((mu-ref[0].float())/sigma).square()
            loss = -torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()+.03*kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([mu],10.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            layer.bias[0].copy_(mu)
            mu.copy_(layer.bias[0])
        history.append(dict(case=case,stats=stats,returns=ret.cpu().tolist(),advantage=adv.cpu().tolist(),
                       bias=mu.item(),delta=(mu-ref[0]).item(),actions=actions.tolist(),loss=loss.item()))
        save(root/'training.json',history)
        print('UPDATE',case,history[-1]['delta'],flush=True)
    torch.save(dict(key='action_expert.head.bias',before=ref.cpu(),after=layer.bias.cpu()),root/'longitudinal.pt')
    patch = torch.load(root/'longitudinal.pt',weights_only=True)
    assert torch.equal(patch['before'][1:],patch['after'][1:])
    layer.bias.copy_(patch['before'])
    layer.bias.copy_(patch['after'])
    report = dict(context='umt5',steps=2,seed=42,results={})
    for case in TEST:
        report['results'][case[0]] = episode(worker,catalog,predict,case,root/case[0])
        save(root/'evaluation.json',report)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--base',type=Path,default=Path('/mnt/d/SparseDrive_runs'))
    p.add_argument('--repo',type=Path,default=Path('/mnt/d/Git/SimWAM'))
    opt = p.parse_args()
    root = opt.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(opt.repo/'wsl'))
    from waymo_policy import load,predict
    torch.set_num_threads(4)
    ctx = torch.load(opt.base/'umt5/context.pt',weights_only=True)['context'].cuda()
    args = make_parser().parse_args(['--output',str(root),'--scratch',str(root)])
    worker = GaussianWorker(args,root)
    try:
        catalog = worker.actor_catalog()
        model = load(opt.base/'simwam_int8',4.)
        train(root,model,worker,catalog,lambda rgb,state,active:predict(model,rgb,state,ctx))
    finally:
        worker.close()
