import argparse
import logging
import os
import random
import sys
import time
from datetime import datetime, timedelta

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from yacs.config import CfgNode

from core.function import train_one_epoch, validate
from core.loss import JointsMSELoss, ReliaPoseLoss
from core.optimizer import Optimizer
from datasets.zoo.posetrack.PoseTrack import PoseTrack
from models import MyVitPose, ReliaPose
from utils.common import TRAIN_PHASE, VAL_PHASE
from utils.utils_save_results import load_checkpoint, save_config, save_model


def setup_distributed():
    """Initialize the process group when running in a distributed environment."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
        dist.init_process_group(
            backend='nccl',
            timeout=timedelta(hours=12)
        )
        torch.cuda.set_device(local_rank)
        return True, rank, world_size, local_rank
    else:
        return False, 0, 1, 0


def setup_logger(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, 'train.log')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode='a')
        ]
    )


def set_seed(config):
    torch.manual_seed(config.SEED)
    torch.cuda.manual_seed(config.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(config.SEED)
    random.seed(config.SEED)


def parse_args():
    parser = argparse.ArgumentParser(description='Pose model training')
    parser.add_argument('--cfg', type=str, default='configs/posetrack2017_VitB.yaml')
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.cfg, 'r') as f:
        cfg = CfgNode.load_cfg(f)

    distributed, rank, world_size, local_rank = setup_distributed()
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    cfg.OUTPUT_DIR = os.path.join(cfg.OUTPUT_DIR, timestamp)

    cfg.freeze()

    set_seed(cfg)

    if rank == 0:
        setup_logger(cfg.OUTPUT_DIR)
    else:
        logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger(__name__)

    if cfg.SAVE_RESULTS and rank == 0:
        writer = SummaryWriter(log_dir=os.path.join(cfg.OUTPUT_DIR, 'tensorboard'))
    else:
        writer = None

    if cfg.MODEL.METHOD == 'MyVitPose':
        model = MyVitPose(cfg, phase=TRAIN_PHASE, device=device).to(device)
        loss = JointsMSELoss(use_target_weight=cfg.LOSS.USE_TARGET_WEIGHT).to(device)
    elif cfg.MODEL.METHOD == 'ReliaPose':
        model = ReliaPose(cfg, phase=TRAIN_PHASE, device=device).to(device)
        loss = ReliaPoseLoss(lambda_aux=cfg.LOSS.LAMBDA_AUX).to(device)
    else:
        raise ValueError(
            f"Unknown MODEL.METHOD {cfg.MODEL.METHOD!r}; "
            "expected 'MyVitPose' or 'ReliaPose'."
        )

    if distributed:
        model = DDP(model, device_ids=[local_rank])

    optimizer = Optimizer(model, cfg).get_optimizer()

    if cfg.TRAIN.LR_SCHEDULER == 'StepLR':
        scheduler = StepLR(optimizer, step_size=cfg.TRAIN.LR_STEP, gamma=cfg.TRAIN.LR_FACTOR)
    elif cfg.TRAIN.LR_SCHEDULER == 'CosineAnnealingLR':
        T_max = cfg.TRAIN.T_MAX if hasattr(cfg.TRAIN, 'T_MAX') else 10
        scheduler = CosineAnnealingLR(optimizer, T_max=T_max)

    train_dataset = PoseTrack(cfg, phase=TRAIN_PHASE)
    val_dataset = PoseTrack(cfg, phase=VAL_PHASE)

    effective_batch_size = cfg.TRAIN.BATCH_SIZE
    per_gpu_batch_size = effective_batch_size // (world_size * cfg.TRAIN.ACCUMULATION_STEPS)

    logger.info(f"Effective batch size: {effective_batch_size}")
    logger.info(f"Per GPU batch size: {per_gpu_batch_size}")
    logger.info(f"World size: {world_size}, Accumulation steps: {cfg.TRAIN.ACCUMULATION_STEPS}")

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if distributed else None
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=per_gpu_batch_size,
        shuffle=(train_sampler is None),  # Shuffling must be disabled when using a sampler.
        num_workers=cfg.WORKERS,
        pin_memory=True,
        sampler=train_sampler,
    )

    val_sampler = DistributedSampler(val_dataset, shuffle=False) if distributed else None
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=cfg.VAL.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.WORKERS,
        pin_memory=True,
        sampler=val_sampler,
    )

    best_perf = 0.0
    best_epoch = 0
    results = {}

    experiment_dir = cfg.OUTPUT_DIR
    os.makedirs(experiment_dir, exist_ok=True)

    if cfg.TRAIN.AUTO_RESUME:
        checkpoint_path = cfg.TRAIN.AUTO_RESUME_PATH
        model, optimizer, start_epoch = load_checkpoint(model, optimizer, checkpoint_path)
    else:
        start_epoch = cfg.TRAIN.BEGIN_EPOCH

    if cfg.SAVE_RESULTS and rank == 0:
        save_config(cfg, experiment_dir)

    logger.info(f"METHOD: {cfg.MODEL.METHOD}---------------------------------")
    logger.info(f"Train set size: {len(train_dataset)}")
    logger.info(f"Val set size: {len(val_dataset)}")
    logger.info(f"Number of epochs: {cfg.TRAIN.END_EPOCH}")

    for epoch in range(start_epoch, cfg.TRAIN.END_EPOCH):

        epoch_start = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        logger.info("=" * 50)
        logger.info(f"Epoch: {epoch}")

        if cfg.SAVE_RESULTS and rank == 0:
            save_examples = (epoch == cfg.TRAIN.BEGIN_EPOCH)
        else:
            save_examples = False

        logger.info("Start training...")
        train_loss, train_acc = train_one_epoch(cfg, train_loader, model, loss, optimizer, epoch,
            output_dir=cfg.OUTPUT_DIR, device=device, experiment_dir=experiment_dir, save_examples=save_examples)

        if cfg.TRAIN.LR_SCHEDULER == 'StepLR' or cfg.TRAIN.LR_SCHEDULER == 'CosineAnnealingLR':
            scheduler.step()

        logger.info("Start validating...")
        performance_values, perf_indicator, val_loss, val_acc = validate(
            cfg, val_loader, val_dataset, model, loss, cfg.OUTPUT_DIR, epoch,
            device=device, distributed=distributed, rank=rank, world_size=world_size
        )

        if distributed:
            dist.barrier()

        if writer:
            writer.add_scalar('Loss/train', train_loss, epoch)
            writer.add_scalar('Loss/val', val_loss, epoch)
            writer.add_scalar('Acc/train', train_acc, epoch)
            writer.add_scalar('Acc/val', val_acc, epoch)
            writer.add_scalar('Perf/indicator', perf_indicator, epoch)
            writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

        results[epoch] = {
            'performance_values': performance_values,
            'perf_indicator': perf_indicator,
            'loss': val_loss,
        }

        if cfg.SAVE_RESULTS and rank == 0:
            if cfg.TRAIN.LR_SCHEDULER == 'StepLR' or cfg.TRAIN.LR_SCHEDULER == 'CosineAnnealingLR':
                save_model(model, optimizer, epoch, experiment_dir, scheduler, is_best=(perf_indicator > best_perf))
            else:
                save_model(model, optimizer, epoch, experiment_dir,None,  is_best=(perf_indicator > best_perf))

        if perf_indicator > best_perf:
            best_perf = perf_indicator
            best_epoch = epoch

        epoch_time = time.time() - epoch_start
        if rank == 0:
            logger.info(f"Epoch {epoch} total time: {epoch_time // 60:.0f} min {epoch_time % 60:.2f} sec")

    logger.info(f"Best performance: {best_perf}")
    logger.info(f"Best epoch: {best_epoch}")
    if writer:
        writer.close()
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
