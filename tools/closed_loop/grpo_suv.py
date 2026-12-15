"""Episode-level GRPO on a bounded lateral residual for straight Waymo 002."""
import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Normal, kl_divergence
from suv_demo import CASES, GaussianWorker, build_policy, make_parser, rollout, save

TRAIN = [('lead_brake', 25), ('cutin', 23), ('cutout', 27), ('lead_brake', 21)]
TEST = [('lead_brake', 24), ('cutin', 26), ('cutout', 22), ('lead_cruise', 28)]


def adapter(z):
    gain = 1 - 0.95 * math.tanh(z)
    def correct(plan, speed):
        plan[:, 0] *= gain
        return plan
    return correct


def metrics(rows):
    lat = np.abs([r['ego_left'] for r in rows])
    distance = rows[-1]['ego_s'] - rows[0]['ego_s']
    overlap = any(-1 in r['overlap'] for r in rows)
    acc = np.diff([r['ego_speed'] for r in rows]) / np.diff([r['t'] for r in rows])
    rough = np.abs(np.diff(acc)).mean()
    score = -lat.mean() - .5 * lat[-1] + .02 * distance - 20 * overlap - .05 * rough
    return dict(reward=float(score), mae=float(lat.mean()), end=float(lat[-1]),
                distance=float(distance), overlap=overlap, acc_change=float(rough))


def experiment(root, worker, model, catalog, seed, evaluate):
    def episode(case, z, directory, images):
        name, gap = case
        cfg = json.loads((CASES / (name + '.json')).read_text())
        cfg['spawn']['forward_m'] = gap
        rows = rollout(worker, model, cfg, catalog, directory, 'policy', 8, False,
                       adapter=None if z is None else adapter(z), images=images)
        return metrics(rows)

    rng = torch.Generator().manual_seed(seed)
    mean = torch.nn.Parameter(torch.tensor(0.))
    opt = torch.optim.Adam([mean], lr=.085)
    ref = Normal(torch.tensor(0.), .55)
    history = []
    for i, case in enumerate([] if evaluate else TRAIN):
        old = Normal(mean.detach().clone(), ref.scale)
        z = old.loc + old.scale * torch.randn(6, generator=rng)
        stats = [episode(case, float(a), root / 'train' / f'{i}_{j}', False)
                 for j, a in enumerate(z)]
        rewards = torch.tensor([s['reward'] for s in stats])
        adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)
        for _ in range(4):
            policy = Normal(mean, ref.scale)
            ratio = (policy.log_prob(z) - old.log_prob(z)).exp()
            objective = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv)
            loss = -objective.mean() + .025 * kl_divergence(policy, ref)
            opt.zero_grad()
            loss.backward()
            opt.step()
        history.append(dict(case=case, old=float(old.loc), mean=float(mean.detach()),
                            z=z, stats=stats, advantage=adv, loss=float(loss.detach())))
        save(root / 'training.json', history)
        print('UPDATE', i, case, float(mean.detach()), rewards.tolist(), flush=True)
    if not evaluate:
        save(root / 'policy.json', dict(mean=float(mean.detach()), seed=seed, std=.55))
    z = float(json.loads((evaluate or (root / 'policy.json')).read_text())['mean'])
    result = {}
    for case in TEST:
        name = case[0]
        result[name] = {key: episode(case, action, root / key / name, True)
                        for key, action in [('baseline', None), ('grpo', z)]}
        print('TEST', name, result[name], flush=True)
    for key in ['baseline', 'grpo']:
        print('SUMMARY', key, {k: round(float(np.mean([r[key][k] for r in result.values()])), 5)
                               for k in ['mae', 'end', 'distance', 'overlap', 'acc_change']})
    save(root / 'evaluation.json', dict(test=TEST, mean=z, gain=1-.95*math.tanh(z), cases=result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--evaluate', type=Path, help='Use policy.json; skip training')
    parser.add_argument('--seed', type=int, default=42)
    opt = parser.parse_args()
    root = opt.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(opt.seed)
    torch.backends.cudnn.deterministic = True
    with tempfile.TemporaryDirectory(prefix='grpo_') as tmp:
        args = make_parser().parse_args(['--output', str(root), '--scratch', tmp,
                                         '--lidar-forward', '.985793'])
        worker = GaussianWorker(args, Path(tmp))
        try:
            catalog = worker.actor_catalog()
            model = build_policy(args, Path(tmp))
            model.requires_grad_(False)
            experiment(root, worker, model, catalog, opt.seed, opt.evaluate)
        finally:
            worker.close()


if __name__ == '__main__':
    main()
