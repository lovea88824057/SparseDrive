"""GRPO on SparseDrive's native final planning classifier. Waymo 002 only."""
import argparse
import gc
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical, kl_divergence
from suv_demo import CASES, GaussianWorker, build_policy, make_parser, rollout, save

TRAIN = [('lead_brake', 21), ('cutin', 23), ('cutout', 27), ('lead_brake', 25)]
TEST = [('lead_brake', 24), ('cutin', 26), ('cutout', 22), ('lead_cruise', 28)]
TEMP = 1.5


def score(rows):
    lateral = np.abs([r['ego_left'] for r in rows])
    progress = rows[-1]['ego_s'] - rows[0]['ego_s']
    acc = np.diff([r['ego_speed'] for r in rows]) / np.diff([r['t'] for r in rows])
    rough = np.abs(np.diff(acc)).mean()
    hit = any(-1 in r['overlap'] for r in rows)
    risk, ttc, headway = [], [], []
    for r in rows:
        npc = r['npc']
        # Logged path is a proxy, not a map. Gap is bumper-to-bumper along this path.
        gap = npc['distance'] - r['ego_s'] - 1.5 - 2.04 - 4.307956 / 2
        ahead = abs(r['ego_left']-npc['left_m']) < 1.9 and gap > -5.7
        closing = r['ego_speed'] - npc['speed']
        th = max(gap, 0) / max(r['ego_speed'], .1) if ahead else 99.
        tc = max(gap, 0) / closing if ahead and closing > .01 else 99.
        risk.append(max(0, 1-th/1.2) + max(0, 1-tc/3))
        ttc.append(tc)
        headway.append(th)
    reward = (.04*progress - lateral.mean() - .5*lateral[-1] - .05*rough
              - 20*hit - 2*np.mean(risk) - np.maximum(lateral-1.75, 0).mean())
    return dict(reward=float(reward), mae=float(lateral.mean()), end=float(lateral[-1]),
                progress=float(progress), hit=hit, rough=float(rough), risk=float(np.mean(risk)),
                ttc=float(min(ttc)), headway=float(min(headway)))


def config(case):
    name, gap = case
    cfg = json.loads((CASES / (name + '.json')).read_text())
    cfg['spawn']['forward_m'] = gap
    return cfg


class Sampler:
    def __init__(self, model, seed):
        layers = [(n, m) for n, m in model.named_modules() if n.endswith('plan_cls_branch')]
        name, branch = layers[-1]
        self.layer = branch[-1]
        self.name = name + '.' + str(len(branch)-1) + '.weight'
        self.weight = self.layer.weight
        assert self.weight.dtype == torch.float32 and self.weight.shape[0] == 1
        self.weight.requires_grad_(True)
        self.reference = self.weight.detach().clone()
        self.hook = self.layer.register_forward_hook(self.capture)
        self.rng = torch.Generator().manual_seed(seed)
        self.steps = []
        self.force = None
        self.sample = False
        print('TRAINABLE', self.name, self.weight.numel(), flush=True)

    def capture(self, module, inputs, output):
        self.x = inputs[0].detach().float().reshape(3, 6, -1)[2].clone()
        self.raw = output.detach().float().reshape(3, 6)[2].clone()

    def __call__(self, output, index, active):
        nav = output['navigation_audit']
        assert nav['branch_index'] == 2
        paths = output['planning'][2].numpy()
        assert paths.shape == (6, 6, 2)
        scores = output['planning_score'][2].float().cpu()
        # The decoder subtracts a large constant on colliding modes. Check the mask.
        raw = self.raw.cpu()
        allowed = scores > 0
        assert allowed.any() and torch.isfinite(raw).all()
        torch.testing.assert_close(raw.sigmoid()[allowed], scores[allowed], atol=.001, rtol=.002)
        logits = raw.masked_fill(~allowed, -1e4)
        greedy = int(nav['selected_mode'])
        assert abs(float(logits[greedy]-logits.max())) < .001
        prob = (logits / TEMP).softmax(-1)
        action = greedy
        if active and self.sample:
            action = int(torch.multinomial(prob, 1, generator=self.rng))
            self.steps.append((self.x.detach().cpu().clone(), raw, allowed, action, prob[action].log()))
        elif active and index == 20 and self.force is not None:
            action = self.force
        return paths[action].copy(), dict(action=action, greedy=greedy, raw=raw.numpy(),
                                         allowed=allowed.numpy(), prob=prob.numpy(), paths=paths)

    def update(self, episodes, optimizer):
        rewards = torch.tensor([s['reward'] for s in episodes], device='cuda')
        adv = (rewards-rewards.mean())/(rewards.std(unbiased=False)+1e-6)
        x, raw, mask, action, logp = zip(*self.steps)
        device = self.weight.device
        x, raw, mask, logp = [torch.stack(v).to(device) for v in (x, raw, mask, logp)]
        action = torch.tensor(action, device=device)
        assert len(action) == len(rewards)*8
        adv = adv.repeat_interleave(8)
        old = self.weight.detach().clone()
        # Exact behavior logits as offset for small fp16 inference rounding differences.
        def dist(w):
            scores = raw + (x @ (w-old).T).squeeze(-1)
            return Categorical(logits=scores.masked_fill(~mask, -1e4)/TEMP)
        ref = dist(self.reference)
        for epoch in range(4):
            current = dist(self.weight)
            ratio = (current.log_prob(action)-logp).exp()
            if epoch == 0:
                torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-5, rtol=1e-5)
            kl = kl_divergence(current, ref).mean()
            loss = -torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv).mean() + .04*kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([self.weight], 1., error_if_nonfinite=True)
            optimizer.step()
        self.steps.clear()
        return dict(returns=rewards.tolist(), advantage=adv[::8].tolist(), loss=loss.item(),
                    kl=kl_divergence(dist(self.weight), ref).mean().item(),
                    delta=(self.weight.detach()-old).norm().item(), actions=action.tolist())


def export(model, sampler, path):
    sampler.hook.remove()
    trained = sampler.weight.detach().cpu()
    assert not torch.equal(trained, sampler.reference.cpu())
    original = torch.load(path[0], map_location='cpu')
    state = original.get('state_dict', original)
    key = next(k for k in state if k.removeprefix('module.') == sampler.name)
    torch.testing.assert_close(state[key].float(), sampler.reference.cpu(), atol=0, rtol=0)
    state[key] = trained.to(state[key].dtype)
    torch.save({'state_dict': state}, path[1])
    del original, state
    return key


def verify(path, key):
    import hashlib
    def fingerprints(state):
        return {k: (tuple(t.shape), t.dtype, hashlib.sha256(t.contiguous().numpy()).digest())
                for k, t in state.items()}
    original = torch.load(path[0], map_location='cpu')
    state = original.get('state_dict', original)
    before = fingerprints(state)
    ref = state[key].float().clone()
    del state, original
    gc.collect()
    loaded = torch.load(path[1], map_location='cpu')['state_dict']
    after = fingerprints(loaded)
    assert before.keys() == after.keys()
    changed = [k for k in before if before[k] != after[k]]
    assert changed == [key]
    delta = (loaded[key].float()-ref).flatten()
    if 'plan_reg_branch' in key:
        rows = delta.reshape(12, -1)
        assert not rows[1::2].count_nonzero()
    return dict(key=key, numel=delta.numel(), changed=int(delta.count_nonzero()),
                l2=delta.norm().item(), tensors=len(before))


def train(root, args, work, worker, catalog, seed):
    model = build_policy(args, work).requires_grad_(False)
    sampler = Sampler(model, seed)
    optimizer = torch.optim.Adam([sampler.weight], lr=.003)
    def trial(case, folder):
        return rollout(worker, model, config(case), catalog, folder, 'policy', 8, False,
                       images=False, choose=sampler)
    oracle = []
    for m in range(6):
        sampler.force = m
        rows = trial(TRAIN[0], root / 'oracle' / str(m))
        first = rows[0]['decision']
        assert first['action'] == m
        oracle.append(dict(mode=m, greedy=first['greedy'], allowed=bool(first['allowed'][m]),
                           endpoint=rows[0]['plan'][-1], **score(rows)))
        print('ORACLE', oracle[-1], flush=True)
    save(root / 'oracle.json', oracle)
    sampler.force = None
    sampler.sample = True
    history = []
    for i, case in enumerate(TRAIN):
        results = [score(trial(case, root / 'train' / f'{i}_{j}')) for j in range(6)]
        update = sampler.update(results, optimizer)
        history.append(dict(case=case, stats=results, **update))
        save(root / 'training.json', history)
        print('UPDATE', i, case, update['delta'], update['kl'], flush=True)
    path = (args.checkpoint, root / 'sparsedrive_stage2_grpo_cls.pth')
    key = export(model, sampler, path)
    return path, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--branch', choices=['cls', 'reg', 'lora'], default='cls')
    parser.add_argument('--evaluate', type=Path, help='Audit and evaluate an existing stage2 checkpoint')
    opt = parser.parse_args()
    checkpoint = opt.evaluate.resolve() if opt.evaluate else None
    root = opt.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(opt.seed)
    torch.backends.cudnn.deterministic = True
    with tempfile.TemporaryDirectory(prefix='grpo_head_') as tmp:
        args = make_parser().parse_args(['--output', str(root), '--scratch', tmp,
                                         '--lidar-forward', '.985793'])
        if checkpoint:
            paths = (args.checkpoint, checkpoint)
            suffix = 'plan_reg_branch.4.bias' if opt.branch == 'reg' else 'plan_cls_branch.6.weight'
            if opt.branch == 'lora':
                suffix = 'plan_reg_branch.4.weight'
            key = 'head.motion_plan_head.layers.21.' + suffix
            diff = verify(paths, key)
            print('VERIFIED', diff, flush=True)
        worker = GaussianWorker(args, Path(tmp))
        try:
            catalog = worker.actor_catalog()
            trainer = train
            if opt.branch == 'reg':
                from grpo_reg import train as trainer
            elif opt.branch == 'lora':
                from grpo_lora import train as trainer
            if not checkpoint:
                paths, key = trainer(root, args, Path(tmp), worker, catalog, opt.seed)
                gc.collect()
                torch.cuda.empty_cache()
                worker.close()
                diff = verify(paths, key)
                worker = GaussianWorker(args, Path(tmp))
                catalog = worker.actor_catalog()
            print('AUDIT', diff, flush=True)
            save(root / 'weights.json', diff)
            results = {}
            for label, path in zip(['baseline', 'grpo'], paths):
                args.checkpoint = str(path)
                model = build_policy(args, Path(tmp))
                results[label] = {}
                for case in TEST:
                    rows = rollout(worker, model, config(case), catalog, root / label / case[0],
                                   'policy', 8, False)
                    stats = score(rows)
                    stats['modes'] = [r['nav']['selected_mode'] for r in rows[:-1]]
                    results[label][case[0]] = stats
                    print('EVAL', label, case, stats, flush=True)
                del model
                gc.collect()
                torch.cuda.empty_cache()
            save(root / 'evaluation.json', dict(seed=opt.seed, train=TRAIN, test=TEST,
                                                results=results, weights=diff))
            print('EVALUATED', root, flush=True)
        finally:
            worker.close()


if __name__ == '__main__':
    main()
