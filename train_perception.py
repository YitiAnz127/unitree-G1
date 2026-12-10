"""Train and evaluate the G1 ray fan using labelled ray hits in MuJoCo scenes."""

import argparse
import inspect
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from perception import (MODEL_VERSION, OBSTACLE_DISTANCE, SECTOR_ANGLES, _scan_mujoco,
                        make_network)


TERRAINS = ('flat', 'slope', 'curb', 'drop', 'void')


def vector(values):
    return ' '.join(f'{value:.6f}' for value in values)


def geom(name, kind, pos, size, **attributes):
    values = dict(name=name, type=kind, pos=vector(pos), size=vector(size), group='5',
                  **attributes)
    return '<geom ' + ' '.join(f'{k}="{v}"' for k, v in values.items()) + '/>'


def make_scene(rng, terrain):
    slope = rng.choice((-1, 1)) * rng.uniform(0.025, 0.17) if terrain == 'slope' else 0.0
    drop = rng.uniform(0.025, 0.105) if terrain == 'curb' else rng.uniform(0.24, 0.62)
    base = []
    if terrain in ('slope', 'flat'):
        base.append(geom('floor', 'plane', [0, 0, 0], [10, 10, 0.1],
                         euler=vector((0, -np.arctan(slope), 0))))
    else:
        base.append(geom('deck', 'box', [-5, 0, -0.09], [5, 12, 0.09]))
        if terrain != 'void':
            base.append(geom('lower', 'plane', [0, 0, -drop], [10, 10, 0.1]))

    def floor_at(x):
        if terrain in ('slope', 'flat'):
            return slope * x
        return 0.0 if x <= 0 else -drop

    for i in range(rng.integers(2, 8)):
        x, y = rng.uniform(-2.8, 2.8, 2)
        if terrain == 'void' and x > 0:
            continue
        bottom = floor_at(x)
        height = rng.uniform(0.33, 1.8)
        shape = rng.choice(('wall', 'pedestrian', 'bollard', 'table'))
        if shape in ('pedestrian', 'bollard'):
            radius = rng.uniform(0.12, 0.32) if shape == 'pedestrian' else rng.uniform(0.07, 0.2)
            base.append(geom(f'obj{i}', 'cylinder', [x, y, bottom + height/2], [radius, height/2]))
        elif shape == 'table':
            half_x, half_y = rng.uniform(0.24, 0.60, 2)
            top = rng.uniform(0.63, 0.84)
            base.append(geom(f'top{i}', 'box', [x, y, bottom + top], [half_x, half_y, 0.055]))
            for leg, (dx, dy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
                base.append(geom(f'leg{i}_{leg}', 'box',
                            [x + dx*(half_x-0.045), y + dy*(half_y-0.045), bottom + top/2],
                            [0.04, 0.04, top/2]))
        else:
            base.append(geom(f'obj{i}', 'box', [x, y, bottom + height/2],
                             [rng.uniform(0.09, 0.70), rng.uniform(0.15, 1.2), height/2],
                             euler=vector((0, 0, rng.uniform(-np.pi, np.pi)))))
    xml = '<mujoco><compiler angle="radian"/><worldbody>' + ''.join(base) + '</worldbody></mujoco>'
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, floor_at


def sample_data(seed, scenes, views):
    rng = np.random.default_rng(seed)
    scans, labels, terrains = [], [], []
    for scene_index in range(scenes):
        terrain = TERRAINS[scene_index % len(TERRAINS)]
        model, data, floor_at = make_scene(rng, terrain)
        lower_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'lower')
        for _ in range(views):
            x = rng.uniform(-2.0, -0.08) if terrain in ('drop', 'curb', 'void') else rng.uniform(-2, 2)
            y = rng.uniform(-1.8, 1.8)
            heading = rng.uniform(-np.pi * 0.72, np.pi * 0.72)
            ground = floor_at(x)
            height = rng.uniform(0.88, 1.14)
            estimate = ground + rng.uniform(-0.065, 0.065)
            rays, hits = _scan_mujoco(model, data, (x, y, ground+height), heading, estimate, None)
            obstacle = np.min(rays[:, :2], axis=1) < OBSTACLE_DISTANCE
            lower = (hits[:, 2:] == lower_id) if terrain == 'drop' else np.zeros_like(hits[:, 2:], bool)
            unsupported = ((hits[:, 2:] < 0) | lower).any(axis=1)
            # Range noise is applied only to actual returns. Missing physical
            # returns retain their range-limit sentinel; outages are handled by valid/stop.
            noisy = np.where(hits >= 0, rays + rng.normal(0, 0.008, rays.shape), rays)
            scans.append(noisy.astype(np.float32))
            labels.append(np.stack((obstacle, unsupported), axis=-1))
            terrains.extend([terrain] * len(SECTOR_ANGLES))
    return (np.concatenate(scans), np.concatenate(labels).astype(np.float32), np.asarray(terrains))


def evaluate(model, sample, device):
    rays, target, terrain = sample
    with torch.inference_mode():
        scores = model(torch.from_numpy(rays).to(device)).cpu().numpy()
    positive = scores >= 0.5
    result = {}
    for i, name in enumerate(('obstacle', 'edge')):
        def counts(mask):
            expected = target[mask, i].astype(bool)
            pred = positive[mask, i]
            tp, tn = int((expected & pred).sum()), int((~expected & ~pred).sum())
            fp, fn = int((~expected & pred).sum()), int((expected & ~pred).sum())
            return dict(tp=tp, tn=tn, fp=fp, fn=fn, recall=tp/(tp+fn) if tp+fn else None,
                        specificity=tn/(tn+fp) if tn+fp else None)
        result[name] = {'all': counts(np.ones(len(target), bool)),
                        'by_terrain': {t: counts(terrain == t) for t in TERRAINS}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--scenes', type=int, default=125)
    parser.add_argument('--views', type=int, default=24)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--validation-scenes', type=int, default=0)
    parser.add_argument('--warm-start', type=Path)
    parser.add_argument('--cosine', action='store_true')
    parser.add_argument('--lr', type=float, default=.002)
    parser.add_argument('--save-data', action='store_true', help='Archive the actual sampled train/validation arrays')
    args = parser.parse_args()
    if args.scenes < 5 or args.views < 1 or args.epochs < 1:
        parser.error('need at least five scenes and positive views and epochs')
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA training but CUDA is unavailable')
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=not args.save_data)
    train = sample_data(args.seed, args.scenes, args.views)
    datasets = {}
    if args.save_data:
        from export_datasets_v3 import stage_shards
        data_dir = args.out / 'data'
        data_dir.mkdir()

        def archive(split, seed, scenes, sample):
            count = args.views * len(SECTOR_ANGLES)
            groups = [(i, TERRAINS[i % len(TERRAINS)], None, count) for i in range(scenes)]
            desc = stage_shards(data_dir, split, sample[0], sample[1].astype(np.uint8), groups, 32_000_000)
            desc.update(split_seed=seed, views_per_scene=args.views)
            datasets[split] = desc

        archive('train', args.seed, args.scenes, train)
    rays = torch.from_numpy(train[0]).to(device)
    labels = torch.from_numpy(train[1]).to(device)
    model = make_network().to(device)
    if args.warm_start:
        initial = torch.load(args.warm_start, map_location='cpu', weights_only=True)
        if initial['version'] != MODEL_VERSION:
            raise ValueError('Incompatible perception checkpoint')
        model.load_state_dict(initial['state_dict'])
    validation_seed = args.seed + 30787
    validation = None
    if args.validation_scenes:
        valid = sample_data(validation_seed, args.validation_scenes, args.views)
        validation = tuple(torch.from_numpy(a).to(device) for a in valid[:2])
        if args.save_data:
            archive('validation', validation_seed, args.validation_scenes, valid)
    if args.save_data:
        (data_dir/'manifest.json').write_text(json.dumps(datasets,indent=2),encoding='utf8')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00008)
                 if args.cosine else None)
    history, best_state, best_epoch, best_loss = [], None, 0, float("inf")
    if args.warm_start and validation is not None and args.save_data:
        with torch.inference_mode():
            best_loss = float(F.binary_cross_entropy_with_logits(model.logits(validation[0]),validation[1]))
        best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    initial_validation_bce = best_loss if np.isfinite(best_loss) else None
    print(f'{len(rays)} labelled training sectors on {device}', flush=True)
    for epoch in range(args.epochs):
        total = torch.zeros((),device=device)
        lr = optimizer.param_groups[0]["lr"]
        for indices in torch.randperm(len(rays), device=device).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model.logits(rays[indices]), labels[indices])
            loss.backward()
            optimizer.step()
            total += loss.detach()*len(indices)
        row = {"epoch":epoch+1,"train_bce":float(total)/len(rays),"lr":lr}
        if validation is not None:
            with torch.inference_mode():
                vloss = float(F.binary_cross_entropy_with_logits(model.logits(validation[0]),validation[1]))
            row["validation_bce"] = vloss
            if vloss < best_loss:
                best_loss, best_epoch = vloss, epoch+1
                best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        history.append(row)
        if scheduler:
            scheduler.step()
        if (epoch + 1) % 20 == 0:
            print(json.dumps(row), flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    test_scenes = max(30, args.scenes//3)
    test_seed = args.seed + 90191
    test = sample_data(test_seed, test_scenes, args.views)
    report = dict(train_seed=args.seed, test_seed=test_seed, train_scenes=args.scenes,
                  validation_seed=validation_seed,validation_scenes=args.validation_scenes,
                  selected_epoch=best_epoch if best_state is not None else args.epochs,
                  warm_start=args.warm_start.name if args.warm_start else None, history=history,
                  initial_validation_bce=initial_validation_bce,learning_rate=args.lr,
                  test_scenes=test_scenes, views_per_scene=args.views, epochs=args.epochs,
                  training_sectors=len(rays), test_sectors=len(test[0]), device=str(device),
                  torch_version=str(torch.__version__), mujoco_version=mujoco.__version__,
                  sensor_metrics=evaluate(model, test, device))
    model.to('cpu')
    torch.save(dict(version=MODEL_VERSION, state_dict=model.state_dict()), args.out/'perception.pt')
    batch = torch.from_numpy(test[0][:3*len(SECTOR_ANGLES)]).reshape(3, len(SECTOR_ANGLES), 5)
    options = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(model, batch, str(args.out/'perception.onnx'), input_names=['rays'],
                      output_names=['risk'], dynamic_axes={'rays': {0:'batch', 1:'sector'},
                      'risk': {0:'batch', 1:'sector'}}, opset_version=17, **options)
    import onnxruntime as ort
    session = ort.InferenceSession(str(args.out/'perception.onnx'), providers=['CPUExecutionProvider'])
    actual = session.run(None, {'rays':batch.numpy()})[0]
    with torch.inference_mode():
        expected = model(batch).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
    report['onnx_max_abs_error'] = float(np.abs(actual-expected).max())
    (args.out/'perception_metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['sensor_metrics']), flush=True)


if __name__ == '__main__':
    main()
