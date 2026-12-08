import _init_paths
import argparse
import os
import random
import time
import json
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data
from torch.autograd import Variable
from torch.cuda.amp import autocast, GradScaler

#from datasets.mp6d.dataset import PoseDataset as PoseDataset_mp6d
from datasets.ycb.dataset import PoseDataset as PoseDataset_ycb
from datasets.linemod.dataset import PoseDataset as PoseDataset_linemod

from lib.network import PoseNet, PoseRefineNet
from lib.loss import Loss
from lib.loss_refiner import Loss_refine
from lib.utils import setup_logger


parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='linemod')
parser.add_argument('--dataset_root', default='./datasets/linemod/Linemod_preprocessed')

parser.add_argument('--pcpe_scale', type=float, default=1.0)
"3.31add"

parser.add_argument('--batch_size', type=int, default=4)
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--accum_steps', type=int, default=1, help='gradient accumulation steps (1=no accumulation)')

parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--w', type=float, default=0.015)
parser.add_argument('--noise_trans', type=float, default=0.03)

parser.add_argument('--iteration', type=int, default=2)
parser.add_argument('--nepoch', type=int, default=100)
parser.add_argument('--start_epoch', type=int, default=0)

parser.add_argument('--resume_posenet', type=str, default='', help='resume PoseNet weights (legacy)')
parser.add_argument('--resume_refinenet', type=str, default='', help='resume RefineNet weights (legacy)')
parser.add_argument('--resume', type=str, default='', help='resume lightweight ckpt_last/best (optional)')

parser.add_argument('--repeat_epoch', type=int, default=5, help='passes over train loader each epoch (-1=dataset default)')

parser.add_argument('--mp6d_train_source', type=str, default='syn', help='mp6d train source: syn | real | mix')
parser.add_argument('--mp6d_real_test_ratio', type=float, default=0.3, help='mp6d real test ratio per scene')
parser.add_argument('--mp6d_max_meta', type=int, default=0, help='limit number of meta files (0=no limit)')

parser.add_argument('--auto_hard', action='store_true', help='enable auto refresh hard-sample sampler')
parser.add_argument('--hard_k_init', type=float, default=2.5)
parser.add_argument('--hard_k_min', type=float, default=1.5)
parser.add_argument('--refresh_freq', type=int, default=0)
parser.add_argument('--refresh_p95_delta', type=float, default=0.05)
parser.add_argument('--refresh_trim_delta', type=float, default=0.02)
parser.add_argument('--refresh_target_frac', type=float, default=0.10)

parser.add_argument('--auto_refine_if_plateau', action='store_true',
                    help='if plateau persists, switch to refine even if refine_margin not met')
parser.add_argument('--refine_margin', type=float, default=0.03)
parser.add_argument('--plateau_patience', type=int, default=3)

# ablation / fusion control
parser.add_argument('--seed', type=int, default=0, help='0=random seed, otherwise fixed seed')
parser.add_argument('--num_points_override', type=int, default=0, help='override dataset default num_points when > 0')
parser.add_argument('--use_gcte', action='store_true', help='enable GCTE branch')
parser.add_argument('--use_pcpe', action='store_true', help='enable PCPE inside GCTE')
parser.add_argument('--use_grpe', action='store_true', help='enable GRPE inside CrossAttention')
parser.add_argument('--grpe_beta', type=float, default=0.20)
parser.add_argument('--grpe_mode', type=str, default='delta_norm', choices=['delta', 'delta_norm'])
parser.add_argument('--gamma_mode', type=str, default='learnable', choices=['learnable', 'fixed'])
parser.add_argument('--gamma_value', type=float, default=0.20, help='used when gamma_mode=fixed, or as init when gamma_mode=learnable')
parser.add_argument('--branch_mode', type=str, default='mixed', choices=['mixed', 'base_only', 'gcte_only'])
parser.add_argument('--cross_attn_mode', type=str, default='bidir', choices=['bidir', 'rgb_from_geo', 'geo_from_rgb', 'none'])
parser.add_argument('--post_fuse_mode', type=str, default='gate', choices=['gate', 'avg', 'rgb', 'geo'])
parser.add_argument('--gcte_dropout', type=float, default=0.2)
parser.add_argument('--gcte_pcpe_fourier_dim', type=int, default=4)
parser.add_argument('--gcte_pe_scale', type=float, default=0.15)
parser.add_argument('--freeze_gcte_grad', action='store_true')

parser.add_argument('--outf', type=str, default='', help='override output model dir')
parser.add_argument('--log_dir', type=str, default='', help='override log dir')
parser.add_argument('--no_auto_resume', action='store_true', help='disable auto loading ckpt_last.pth')

parser.add_argument('--amp', action='store_true', help='enable mixed precision (AMP)')
parser.add_argument('--eval_every', type=int, default=1, help='run eval every N epochs')
parser.add_argument('--eval_max', type=int, default=0, help='eval only first N test samples (0=all)')

opt = parser.parse_args()
opt.dataset = str(opt.dataset).strip().lower()


def save_ckpt(path, epoch, model, optimizer, best_metric, extra=None):
    state = {
        "epoch": int(epoch),
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "best_metric": float(best_metric),
        "extra": extra or {},
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_ckpt(path, model, optimizer=None, map_location="cuda"):
    ckpt = torch.load(path, map_location=map_location)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(sd, strict=False)
    if optimizer is not None and isinstance(ckpt, dict) and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    best_metric = ckpt.get("best_metric", float("inf")) if isinstance(ckpt, dict) else float("inf")
    start_epoch = (ckpt.get("epoch", 0) + 1) if isinstance(ckpt, dict) else 0
    return best_metric, start_epoch


def _strip_module_prefix(sd: dict) -> dict:
    if any(k.startswith("module.") for k in sd.keys()):
        return {k[len("module."):]: v for k, v in sd.items()}
    return sd


def load_posenet_weights(path: str, model: nn.Module, device: torch.device):
    sd = torch.load(path, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = _strip_module_prefix(sd)

    if "_embed_proj.weight" in sd and "_embed_proj.weight" not in model.state_dict():
        w = sd["_embed_proj.weight"]
        if w.dim() != 2:
            raise RuntimeError(f"_embed_proj.weight expected 2D Linear weight, got {tuple(w.shape)}")
        out_f, in_f = w.shape
        model._embed_proj = nn.Linear(in_f, out_f, bias=("_embed_proj.bias" in sd)).to(device)
        print(f"[PATCH] built _embed_proj Linear(in={in_f}, out={out_f}, bias={('_embed_proj.bias' in sd)})", flush=True)

    missing, unexpected = model.load_state_dict(sd, strict=True)
    print("[RESUME] PoseNet strict=True OK | missing:", missing, "| unexpected:", unexpected, flush=True)


def build_sampler_from_eval(dataset, all_meta, global_p95, k):
    from collections import defaultdict
    from torch.utils.data import WeightedRandomSampler

    by_cls = defaultdict(list)
    for r in all_meta:
        by_cls[int(r['obj_id'])].append(float(r['dis']))

    w_cls = {}
    for c, v in by_cls.items():
        v = np.asarray(v, float)
        cls_p95 = np.quantile(v, 0.95) if len(v) else 0.0
        frac_hi = float(np.mean(v >= global_p95)) if len(v) else 0.0
        w_cls[c] = 1.0 + k * (0.5 * (cls_p95 / max(global_p95, 1e-9)) + 0.5 * frac_hi)

    obj_ids = getattr(dataset, 'list_obj', [1] * len(dataset))
    weights = [float(w_cls.get(int(oid), 1.0)) for oid in obj_ids]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def main():
    print("[BOOT] entered main()", flush=True)
    print("[BOOT] dataset arg =", repr(opt.dataset), "root =", repr(opt.dataset_root), flush=True)

    torch.backends.cudnn.benchmark = True

    opt.manualSeed = int(opt.seed) if int(opt.seed) > 0 else random.randint(1, 10000)
    random.seed(opt.manualSeed)
    torch.manual_seed(opt.manualSeed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if opt.dataset == 'ycb':
        opt.num_objects = 21
        opt.num_points = 1000
        default_outf = 'trained_models/ycb'
        default_log_dir = 'experiments/logs/ycb'
        opt.outf = opt.outf if opt.outf else default_outf
        opt.log_dir = opt.log_dir if opt.log_dir else default_log_dir
        default_repeat = 1
        dataset = PoseDataset_ycb('train', opt.num_points, True, opt.dataset_root, opt.noise_trans, False)
        test_dataset = PoseDataset_ycb('test', opt.num_points, False, opt.dataset_root, 0.0, False)

    elif opt.dataset == 'linemod':
        opt.num_objects = 13
        opt.num_points = 500
        default_outf = 'trained_models/linemod'
        default_log_dir = 'experiments/logs/linemod'
        opt.outf = opt.outf if opt.outf else default_outf
        opt.log_dir = opt.log_dir if opt.log_dir else default_log_dir
        default_repeat = 5
        dataset = PoseDataset_linemod('train', opt.num_points, True, opt.dataset_root, opt.noise_trans, False)
        test_dataset = PoseDataset_linemod('test', opt.num_points, False, opt.dataset_root, 0.0, False)

    elif opt.dataset == 'mp6d':
        opt.num_objects = 20
        opt.num_points = 500
        default_outf = 'trained_models/mp6d'
        default_log_dir = 'experiments/logs/mp6d'
        opt.outf = opt.outf if opt.outf else default_outf
        opt.log_dir = opt.log_dir if opt.log_dir else default_log_dir
        default_repeat = 1

        dataset = PoseDataset_mp6d(
            'train', opt.num_points, True, opt.dataset_root, opt.noise_trans, False,
            train_source=opt.mp6d_train_source, real_test_ratio=opt.mp6d_real_test_ratio,
            max_meta=getattr(opt, "mp6d_max_meta", 0)
        )
        test_dataset = PoseDataset_mp6d(
            'test', opt.num_points, False, opt.dataset_root, 0.0, False,
            train_source="real", real_test_ratio=opt.mp6d_real_test_ratio,
            max_meta=getattr(opt, "mp6d_max_meta", 0)
        )
    else:
        raise ValueError('Unknown dataset: ' + str(opt.dataset))

    if int(getattr(opt, 'num_points_override', 0)) > 0:
        opt.num_points = int(opt.num_points_override)

    if opt.repeat_epoch == -1:
        opt.repeat_epoch = default_repeat

    os.makedirs(opt.log_dir, exist_ok=True)
    os.makedirs(opt.outf, exist_ok=True)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.workers,
        pin_memory=True
    )

    testdataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,  # [PCPE_SENSORS] per-frame errors require batch size 1
        shuffle=False,
        num_workers=opt.workers,
        pin_memory=True
    )

    opt.sym_list = dataset.get_sym_list()
    opt.num_points_mesh = dataset.get_num_points_mesh()

    print('>>>>>>>>----------Dataset loaded!---------<<<<<<<<\n'
          f'length of the training set: {len(dataset)}\n'
          f'length of the testing set: {len(test_dataset)}\n'
          f'number of sample points on mesh: {opt.num_points_mesh}\n'
          f'symmetry object list: {opt.sym_list}', flush=True)

    estimator = PoseNet(
        num_points=opt.num_points,
        num_obj=opt.num_objects,
        use_grpe=opt.use_grpe,
        grpe_beta=opt.grpe_beta,
        grpe_mode=opt.grpe_mode,
        use_gcte=opt.use_gcte,
        use_pcpe=opt.use_pcpe,
        pcpe_scale=opt.pcpe_scale,
        gamma_mode=opt.gamma_mode,
        gamma_value=opt.gamma_value,
        branch_mode=opt.branch_mode,
        cross_attn_mode=opt.cross_attn_mode,
        post_fuse_mode=opt.post_fuse_mode,
        gcte_dropout=opt.gcte_dropout,
        gcte_pcpe_fourier_dim=opt.gcte_pcpe_fourier_dim,
        gcte_pe_scale=opt.gcte_pe_scale,
        freeze_gcte_grad=opt.freeze_gcte_grad,
    ).to(device)
    refiner = PoseRefineNet(num_points=opt.num_points, num_obj=opt.num_objects).to(device)

    criterion = Loss(opt.num_points_mesh, opt.sym_list)
    criterion_refine = Loss_refine(opt.num_points_mesh, opt.sym_list)

    opt.refine_start = False

    if opt.resume_posenet:
        load_posenet_weights(opt.resume_posenet, estimator, device)
        print('[RESUME] PoseNet (legacy weights)', flush=True)

    if opt.resume_refinenet:
        sd = torch.load(opt.resume_refinenet, map_location=device)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        sd = _strip_module_prefix(sd)
        refiner.load_state_dict(sd, strict=False)
        print('[RESUME] RefineNet (legacy weights)', flush=True)
        opt.refine_start = True

    use_amp = bool(opt.amp) and torch.cuda.is_available()
    scaler = GradScaler(enabled=use_amp)

    def make_optimizer():
        return optim.Adam((refiner if opt.refine_start else estimator).parameters(), lr=opt.lr)

    optimizer = make_optimizer()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=opt.nepoch, eta_min=opt.lr * 0.1
    )

    best_test = float('inf')
    start_epoch = int(opt.start_epoch)

    last_ckpt_path = os.path.join(opt.outf, 'ckpt_last.pth')
    if opt.resume and os.path.isfile(opt.resume):
        best_test, start_epoch = load_ckpt(opt.resume, refiner if opt.refine_start else estimator, optimizer, map_location=device)
        print(f"[RESUME] loaded {opt.resume} @epoch={start_epoch - 1}, best={best_test:.6f}", flush=True)
    elif (not opt.no_auto_resume) and os.path.isfile(last_ckpt_path):
        try:
            best_test, start_epoch = load_ckpt(
                last_ckpt_path,
                refiner if opt.refine_start else estimator,
                optimizer,
                map_location=device
            )
            print(f"[RESUME] auto-loaded {last_ckpt_path} @epoch={start_epoch - 1}, best={best_test:.6f}", flush=True)
        except Exception as e:
            print(f"[RESUME] no valid last ckpt: {e}", flush=True)

    st_time = time.time()

    hard_k = float(opt.hard_k_init)
    last_p95 = None
    last_trim95 = None
    plateau_streak = 0

    for epoch in range(start_epoch, opt.nepoch):
        logger = setup_logger(f'epoch{epoch}', os.path.join(opt.log_dir, f'epoch_{epoch}_log.txt'))
        logger.info('Train time {0}, Training started'.format(
            time.strftime("%Hh %Mm %Ss", time.gmtime(time.time() - st_time))
        ))

        if opt.refine_start:
            estimator.eval()
            refiner.train()
        else:
            estimator.train()
            refiner.eval()

        optimizer.zero_grad()

        train_seen = 0
        nan_skip_count = 0
        train_dis_accum = 0.0
        train_iters = 0
        accum = max(1, int(opt.accum_steps))

        for rep in range(int(opt.repeat_epoch)):
            for it, data in enumerate(dataloader, 0):
                points, choose, img, target, model_points, idx = data
                points = points.to(device, non_blocking=True)
                choose = choose.to(device, non_blocking=True)
                img = img.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                model_points = model_points.to(device, non_blocking=True)
                idx = idx.to(device, non_blocking=True)

                bs = int(points.size(0))
                train_seen += bs

                with autocast(enabled=use_amp):
                    pred_r, pred_t, pred_c, emb = estimator(img, points, choose, idx)
                    loss, dis, new_points, new_target = criterion(
                        pred_r, pred_t, pred_c, target, model_points, idx, points, opt.w, opt.refine_start
                    )

                def _finite(name, x):
                    return torch.isfinite(x).all().item()

                if not _finite("pred_r", pred_r):
                    print("[NAN] pred_r non-finite")
                    print("idx =", idx)
                    nan_skip_count += 1; continue

                if not _finite("pred_t", pred_t):
                    print("[NAN] pred_t non-finite")
                    print("idx =", idx)
                    nan_skip_count += 1; continue

                if not _finite("pred_c", pred_c):
                    print("[NAN] pred_c non-finite")
                    print("idx =", idx)
                    nan_skip_count += 1; continue

                if not _finite("loss", loss):
                    print("[NAN] loss non-finite before backward")
                    print("idx =", idx)
                    print("points finite:", torch.isfinite(points).all().item())
                    print("target finite:", torch.isfinite(target).all().item())
                    print("model_points finite:", torch.isfinite(model_points).all().item())
                    nan_skip_count += 1; continue

                if not _finite("dis", dis):
                    print("[NAN] dis non-finite before backward")
                    print("idx =", idx)
                    nan_skip_count += 1; continue
                if opt.refine_start:
                    for _ in range(int(opt.iteration)):
                        with autocast(enabled=use_amp):
                            pr, pt = refiner(new_points, emb, idx)
                            dis, new_points, new_target = criterion_refine(
                                pr, pt, new_target, model_points, idx, new_points
                            )
                        if use_amp:
                            scaler.scale(dis / accum).backward()
                        else:
                            (dis / accum).backward()
                else:
                    if use_amp:
                        scaler.scale(loss / accum).backward()
                    else:
                        (loss / accum).backward()

                train_dis_accum += float(dis.item())
                train_iters += 1

                if ((it + 1) % accum) == 0:
                    avg_dis = train_dis_accum / max(1, train_iters)
                    logger.info('Train time {0} Epoch {1} Iter {2} Seen {3} Avg_dis:{4:.6f}'.format(
                        time.strftime("%Hh %Mm %Ss", time.gmtime(time.time() - st_time)),
                        epoch, (it + 1), train_seen, avg_dis
                    ))

                    if use_amp:
                        scaler.unscale_(optimizer)

                    torch.nn.utils.clip_grad_norm_(
                        (refiner if opt.refine_start else estimator).parameters(), max_norm=1.0
                    )

                    if use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()

                    bad = False
                    for n, p in (refiner if opt.refine_start else estimator).named_parameters():
                        if p is not None and (not torch.isfinite(p).all().item()):
                            print("[NAN] parameter became non-finite:", n)
                            bad = True
                            break

                    if bad:
                        raise RuntimeError("Non-finite parameter after optimizer.step()")

                    optimizer.zero_grad()

                    optimizer.zero_grad()
                    train_dis_accum = 0.0
                    train_iters = 0

        logger.info('Train time {0} Epoch {1} TRAIN FINISH'.format(
            time.strftime("%Hh %Mm %Ss", time.gmtime(time.time() - st_time)), epoch
        ))

        do_eval = (opt.eval_every > 0) and (((epoch + 1) % opt.eval_every == 0) or (epoch == opt.nepoch - 1))

        if do_eval:
            test_logger = setup_logger(f'epoch{epoch}_test', os.path.join(opt.log_dir, f'epoch_{epoch}_test_log.txt'))
            test_logger.info('Test time {0}, Testing started'.format(
                time.strftime("%Hh %Mm %Ss", time.gmtime(time.time() - st_time))
            ))

            if opt.eval_max > 0:
                test_logger.info(f"[TEST] quick eval enabled, eval_max={opt.eval_max}")
            else:
                test_logger.info("[TEST] full eval enabled")

            estimator.eval()
            refiner.eval()

            test_sum = 0.0
            test_cnt = 0
            all_dis = []
            all_meta = []
            sample_base = 0

            with torch.no_grad():
                for jb, data in enumerate(testdataloader, 0):
                    points, choose, img, target, model_points, idx = data
                    points = points.to(device, non_blocking=True)
                    choose = choose.to(device, non_blocking=True)
                    img = img.to(device, non_blocking=True)
                    target = target.to(device, non_blocking=True)
                    model_points = model_points.to(device, non_blocking=True)
                    idx = idx.to(device, non_blocking=True)

                    bs = int(points.size(0))

                    if opt.eval_max > 0 and sample_base >= opt.eval_max:
                        break

                    with autocast(enabled=use_amp):
                        pred_r, pred_t, pred_c, emb = estimator(img, points, choose, idx)
                        _, dis, new_points, new_target = criterion(
                            pred_r, pred_t, pred_c, target, model_points, idx, points, opt.w, opt.refine_start
                        )

                        if opt.refine_start and opt.iteration > 0:
                            for _ in range(int(opt.iteration)):
                                pr, pt = refiner(new_points, emb, idx)
                                dis, new_points, new_target = criterion_refine(
                                    pr, pt, new_target, model_points, idx, new_points
                                )

                    dval = float(dis.item())
                    test_sum += dval * bs
                    test_cnt += bs

                    for b in range(bs):
                        gi = sample_base + b
                        if opt.eval_max > 0 and gi >= opt.eval_max:
                            break
                        try:
                            obj_id = int(test_dataset.list_obj[gi])
                            frame_no = int(test_dataset.list_rank[gi])
                        except Exception:
                            obj_id, frame_no = -1, -1
                        all_dis.append(dval)
                        all_meta.append({'obj_id': obj_id, 'frame_no': frame_no, 'dis': dval})

                    sample_base += bs

            a = np.asarray(all_dis, float) if len(all_dis) else np.asarray([np.nan])
            median = float(np.nanmedian(a))
            p95 = float(np.nanquantile(a, 0.95)) if np.isfinite(a).any() else float('nan')
            trim95 = float(a[a <= p95].mean()) if np.isfinite(p95) else float('nan')

            test_mean = test_sum / max(1, test_cnt)
            test_logger.info(
                '[TEST] n={0} mean={1:.6f} median={2:.6f} p95={3:.6f} trimmed@95={4:.6f}'.format(
                    test_cnt, test_mean, median, p95, trim95
                )
            )
        else:
            test_mean = float('inf')
            p95 = float('nan')
            trim95 = float('nan')
            all_dis = []
            all_meta = []

        # [PCPE_SENSORS] per-frame test errors for offline success-rate / tail analysis
        if do_eval and len(all_meta):
            try:
                np.savez_compressed(os.path.join(opt.outf, f'test_perframe_epoch_{epoch}.npz'),
                    dis=np.asarray([m['dis'] for m in all_meta], np.float32),
                    obj=np.asarray([m['obj_id'] for m in all_meta], np.int16),
                    frame=np.asarray([m['frame_no'] for m in all_meta], np.int32),
                    refine=np.asarray([int(bool(opt.refine_start))], np.int8))
            except Exception as e:
                print('[DUMP] per-frame save failed:', e, flush=True)
        if opt.refine_start:
            torch.save(refiner.state_dict(), os.path.join(opt.outf, f'pose_refine_model_epoch_{epoch}.pth'))
            torch.save(refiner.state_dict(), os.path.join(opt.outf, 'pose_refine_model_current.pth'))
        else:
            torch.save(estimator.state_dict(), os.path.join(opt.outf, f'pose_model_epoch_{epoch}.pth'))
            torch.save(estimator.state_dict(), os.path.join(opt.outf, 'pose_model_current.pth'))

        is_best = do_eval and (test_mean <= best_test)
        if is_best:
            best_test = test_mean

        save_ckpt(
            os.path.join(opt.outf, 'ckpt_last.pth'),
            epoch,
            refiner if opt.refine_start else estimator,
            optimizer,
            best_test,
            extra={'dataset': opt.dataset, 'sym_list': getattr(opt, 'sym_list', None)}
        )

        if is_best:
            if opt.refine_start:
                torch.save(refiner.state_dict(), os.path.join(opt.outf, 'pose_refine_model_best.pth'))
            else:
                torch.save(estimator.state_dict(), os.path.join(opt.outf, 'pose_model_best.pth'))

            save_ckpt(
                os.path.join(opt.outf, 'ckpt_best.pth'),
                epoch,
                refiner if opt.refine_start else estimator,
                optimizer,
                best_test,
                extra={'dataset': opt.dataset, 'sym_list': getattr(opt, 'sym_list', None)}
            )

        scheduler.step()

        if opt.auto_hard and do_eval and len(all_dis) > 0 and np.isfinite(p95):
            global_p95 = p95
            a = np.asarray(all_dis, float)
            hard_frac = float(np.mean(a >= global_p95))

            def rel_improve(old, new):
                if old is None or not np.isfinite(old) or new is None or not np.isfinite(new):
                    return np.inf
                return (old - new) / max(old, 1e-9)

            imp_p95 = rel_improve(last_p95, p95)
            imp_trim = rel_improve(last_trim95, trim95)

            trigger_fixed = (opt.refresh_freq > 0 and (epoch + 1) % opt.refresh_freq == 0)
            trigger_slow = (imp_p95 < opt.refresh_p95_delta and imp_trim < opt.refresh_trim_delta)
            trigger_frac = (hard_frac <= opt.refresh_target_frac)

            should_refresh = trigger_fixed or trigger_slow or trigger_frac

            if should_refresh:
                try:
                    sampler = build_sampler_from_eval(dataset, all_meta, global_p95, hard_k)
                    dataloader = torch.utils.data.DataLoader(
                        dataset,
                        batch_size=opt.batch_size,
                        shuffle=False,
                        sampler=sampler,
                        num_workers=opt.workers,
                        pin_memory=True
                    )
                    if trigger_slow and hard_k > opt.hard_k_min:
                        hard_k = max(opt.hard_k_min, hard_k * 0.85)
                except Exception as e:
                    print(f"[AUTO-HARD] refresh failed: {e}", flush=True)

        if do_eval and (not opt.refine_start):
            if opt.auto_refine_if_plateau:
                if last_p95 is not None and last_trim95 is not None:
                    imp_p95_latest = (last_p95 - p95) / max(last_p95, 1e-9) if np.isfinite(p95) else 0.0
                    imp_trim_latest = (last_trim95 - trim95) / max(last_trim95, 1e-9) if np.isfinite(trim95) else 0.0
                    if imp_p95_latest < opt.refresh_p95_delta and imp_trim_latest < opt.refresh_trim_delta:
                        plateau_streak += 1
                    else:
                        plateau_streak = 0

                if plateau_streak >= opt.plateau_patience:
                    print(f"[AUTO-REFINE] plateau {plateau_streak} epochs -> switch refine", flush=True)
                    opt.refine_start = True
                    for p in estimator.parameters():
                        p.requires_grad = False
                    optimizer = optim.Adam(refiner.parameters(), lr=optimizer.param_groups[0]['lr'])
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=opt.nepoch, eta_min=opt.lr * 0.1
                    )
                    plateau_streak = 0

            if (not opt.refine_start) and (test_mean < opt.refine_margin):
                print(f"[REFINE] switch: test_mean={test_mean:.6f} < refine_margin={opt.refine_margin:.6f}", flush=True)
                opt.refine_start = True
                for p in estimator.parameters():
                    p.requires_grad = False
                optimizer = optim.Adam(refiner.parameters(), lr=optimizer.param_groups[0]['lr'])
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=opt.nepoch, eta_min=opt.lr * 0.1
                )
                try:
                    dataset.refine = True
                    test_dataset.refine = True
                except Exception:
                    pass

        if do_eval:
            last_p95, last_trim95 = p95, trim95

    print("[DONE] training finished", flush=True)


if __name__ == '__main__':
    main()