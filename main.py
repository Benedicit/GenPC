import argparse
import gc
import json
import os
import time
import yaml
import torch
from munch import Munch
from utils.dataUtils import *
from DepthPrompting import DepthPrompting
from ScaleAdapter import *
from utils.loss_util import Completionloss
from fpsample import fps_sampling

import warnings
warnings.filterwarnings("ignore")


def free_gpu_memory():
    gc.collect()
    torch.cuda.empty_cache()


def normalize_with_ground_truth(gt_points, pred_points):
    center = (gt_points.max(axis=0) + gt_points.min(axis=0)) / 2
    extent = (gt_points.max(axis=0) - gt_points.min(axis=0)).max()
    return (gt_points - center) / extent, (pred_points - center) / extent


def normalize_independently(points):
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    extent = (points.max(axis=0) - points.min(axis=0)).max()
    return (points - center) / extent


def sample_to_tensor(points, num_points):
    indices = fps_sampling(points, num_points)
    return torch.from_numpy(points[indices]).unsqueeze(0).float().cuda()


def metric(cfg, flag):
    gt_points = np.asarray(o3d.io.read_point_cloud(f"{cfg.data_path}/GT/{flag}.ply").points).astype(np.float32)
    pred_points = np.asarray(o3d.io.read_point_cloud(f"{cfg.output_path}/{flag}/{flag}_fused.ply").points).astype(np.float32)
    normalized_gt, normalized_pred = normalize_with_ground_truth(gt_points, pred_points)

    completion_cd = Completionloss(loss_func='cd_l1')
    completion_emd = Completionloss(loss_func='emd')
    results = {}
    variants = [
        ('raw', gt_points, pred_points),
        ('normalized', normalized_gt, normalized_pred),
        ('independent', normalize_independently(gt_points), normalize_independently(pred_points)),
    ]
    for name, gt, pred in variants:
        gt_tensor = sample_to_tensor(gt.astype(np.float32), cfg.metric_points)
        pred_tensor = sample_to_tensor(pred.astype(np.float32), cfg.metric_points)
        results[name] = {
            'cd': completion_cd.get_loss(gen=pred_tensor, gt=gt_tensor).item() * 100,
            'emd': completion_emd.get_loss(gen=pred_tensor, gt=gt_tensor).item() * 100,
        }
    return results


def load_partial(cfg, flag):
    xyz, _ = load_xyz(f'{cfg.data_path}/{flag}.ply')
    return torch.tensor(xyz).to(cfg.device)


def generate_images(cfg, flags, timings):
    start = time.time()
    dp = DepthPrompting(cfg)
    timings['load_image_models'] = time.time() - start

    for flag in flags:
        print(f'Processing {flag}...')
        torch.manual_seed(cfg.seed)
        start = time.time()
        dp.getImage(xyz=load_partial(cfg, flag), flag=flag, rgb=None, depth_gen=True, img_gen=True)
        timings[flag] = {'image': time.time() - start}

    del dp
    free_gpu_memory()


def complete_shapes(cfg, flags, timings):
    start = time.time()
    sa = ScaleAdapter(cfg)
    timings['load_shape_models'] = time.time() - start

    results = {}
    for flag in flags:
        print(f'Completing {flag}...')
        start = time.time()
        sa.scaleAdapter(load_partial(cfg, flag), flag)
        sa.scaleReg(flag)
        timings.setdefault(flag, {})['shape'] = time.time() - start

        results[flag] = metric(cfg, flag)
        print(f"{getCategory(flag)}: {results[flag]}")
        with open(object_metrics_path(cfg, flag), 'w') as metrics_file:
            json.dump({'metrics': results[flag], 'timings': timings[flag]}, metrics_file, indent=2)
        free_gpu_memory()

    del sa
    free_gpu_memory()
    return results


def summarize(results, flags):
    for name in ['raw', 'normalized', 'independent']:
        print(f"\n=== {name} coordinates (x100) ===")
        for flag in flags:
            print(f"{flag} {getCategory(flag)}: CD {results[flag][name]['cd']:.3f}, EMD {results[flag][name]['emd']:.3f}")
        average_cd = sum(results[flag][name]['cd'] for flag in flags) / len(flags)
        average_emd = sum(results[flag][name]['emd'] for flag in flags) / len(flags)
        print(f"average: CD {average_cd:.3f}, EMD {average_emd:.3f}")


def object_metrics_path(cfg, flag):
    return f"{cfg.output_path}/{flag}/metrics.json"


def main(cfg, flags, stage):
    flags = [flag for flag in flags if not os.path.exists(object_metrics_path(cfg, flag))]
    if not flags:
        print("All objects already have metrics.")
        return

    timings = {}
    if stage in ['all', 'image']:
        generate_images(cfg, flags, timings)
    if stage == 'image':
        return

    results = complete_shapes(cfg, flags, timings)
    summarize(results, flags)
    with open(f"{cfg.output_path}/results.json", 'w') as results_file:
        json.dump({'metrics': results, 'timings': timings}, results_file, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/config_paper.yaml')
    parser.add_argument('--flags', nargs='+', default=None)
    parser.add_argument('--stage', choices=['all', 'image', 'complete'], default='all')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--output_path', default=None)
    args = parser.parse_args()

    with open(args.config, "r") as config_file:
        cfg = Munch.fromDict(yaml.safe_load(config_file))
    if args.seed is not None:
        cfg.seed = args.seed
    if args.output_path is not None:
        cfg.output_path = args.output_path
    main(cfg, args.flags or cfg.flags, args.stage)
