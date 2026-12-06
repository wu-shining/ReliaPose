import logging
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from datasets.process.heatmaps_process import get_final_preds
from utils.common import TRAIN_PHASE, VAL_PHASE
from .evaluate import accuracy

logger = logging.getLogger(__name__)


def train_one_epoch(cfg, train_loader, model, criterion, optimizer, epoch, output_dir, device, experiment_dir, save_examples=False):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    acc = AverageMeter()

    # Switch to train mode
    model.train()
    if hasattr(model, 'module'):
        model.module.set_phase(TRAIN_PHASE)
    else:
        model.set_phase(TRAIN_PHASE)

    end = time.time()
    total_time = time.time()

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}', mininterval=5.0, leave=False, disable=not sys.stdout.isatty())

    scaler = GradScaler()

    # Define the number of accumulation steps
    accumulation_steps = cfg.TRAIN.ACCUMULATION_STEPS  # Example: 32 steps to simulate a larger batch size

    # Initialize gradient accumulation variables
    optimizer.zero_grad()  # Zero the gradients before starting

    for i, (x, meta, target_heatmaps, target_heatmaps_weight) in enumerate(pbar):
        data_start = time.time()

        # Move input and target data to device
        x = x.to(device, non_blocking=True)
        target_heatmaps = target_heatmaps.to(device, non_blocking=True)
        target_heatmaps_weight = target_heatmaps_weight.to(device, non_blocking=True)
        
        data_time.update(time.time() - data_start)

        # Enable automatic mixed precision (AMP) for efficient training
        with autocast():
            output = model(x, meta)
            loss = criterion(output, target_heatmaps, target_heatmaps_weight)
            loss = loss / accumulation_steps  # Normalize loss by accumulation steps

        # Backpropagate the loss and accumulate gradients
        scaler.scale(loss).backward()

        # Accumulate gradients and perform optimizer step after accumulation_steps
        if (i + 1) % accumulation_steps == 0:
            # Perform optimizer step and update scaler
            scaler.step(optimizer)
            scaler.update()

            # Zero the gradients for the next set of accumulation steps
            optimizer.zero_grad()

        # Compute accuracy
        # _, avg_acc, cnt, _ = accuracy(output.detach().cpu().numpy(), target_heatmaps.detach().cpu().numpy())

        heatmaps_for_acc = output['heatmaps'] if isinstance(output, dict) else output
        _, avg_acc, cnt, _ = accuracy(heatmaps_for_acc.detach().cpu().numpy(), target_heatmaps.detach().cpu().numpy())
        
        # Update running loss and accuracy
        losses.update(loss.item() * accumulation_steps, x.size(0))  # Multiply back by accumulation steps to get the actual loss
        acc.update(avg_acc, cnt)

        # Update timing
        batch_time.update(time.time() - end)
        end = time.time()

        if i % 100 == 0:
            tqdm_desc = f'Epoch {epoch} [Loss: {losses.avg:.6f}] [Acc: {acc.avg:.3f}] [Data: {data_time.avg:.3f}s] [Batch: {batch_time.avg:.3f}s]'
            pbar.set_description(tqdm_desc)

    logger.info(f'Training Epoch {epoch} Summary: Loss {losses.avg:.6f} Acc {acc.avg:.3f}')

    total_time = time.time() - total_time
    logger.info(f'Train time: {total_time // 60:.0f} min {total_time % 60:.2f} sec')

    return losses.avg, acc.avg

# def validate(config, val_loader, val_dataset, model, criterion, output_dir, epoch, device):
#     batch_time = AverageMeter()
#     losses = AverageMeter()
#     acc = AverageMeter()

#     # switch to evaluate mode
#     model.eval()
#     # model.set_phase(VAL_PHASE)
#     if hasattr(model, 'module'):
#         model.module.set_phase(VAL_PHASE)
#     else:
#         model.set_phase(VAL_PHASE)

#     num_samples = len(val_loader.dataset)
#     all_preds = np.zeros((num_samples, config.MODEL.NUM_JOINTS, 3), dtype=np.float32)
#     all_boxes = np.zeros((num_samples, 6))
#     image_path = []
#     filenames = []
#     filenames_map = {}
#     filenames_counter = 0
#     imgnums = []
#     idx = 0

#     pbar = tqdm(val_loader, desc=f'Epoch {epoch}', mininterval=5.0, leave=False, disable=not sys.stdout.isatty())

#     with torch.no_grad():
#         end = time.time()
#         #for i, (input_prev, input_x, input_next, meta, target_heatmaps, target_heatmaps_weight) in enumerate(pbar):
#         for i, (x, meta, target_heatmaps, target_heatmaps_weight) in enumerate(pbar):

#             #x = torch.stack([input_prev, input_x, input_next], dim=1).to(device, non_blocking=True)

#             x = x.to(device, non_blocking=True)
#             target_heatmaps = target_heatmaps.to(device, non_blocking=True)
#             target_heatmaps_weight = target_heatmaps_weight.to(device, non_blocking=True)

#             with autocast():
#                 output = model(x, meta)
#                 #pred_coor = output.pred_jts.detach().cpu().numpy()
#                 #score_coor = output.maxvals.detach().cpu().numpy()

#                 loss = criterion(output, target_heatmaps, target_heatmaps_weight)

#             _, avg_acc, cnt, _ = accuracy(output.detach().cpu().numpy(), target_heatmaps.detach().cpu().numpy())
            
#             # get len batch size
#             acc.update(avg_acc, cnt)
#             losses.update(loss.item(), x.size(0))

#             # for evaluation
#             for ff in range(len(meta['image'])):
#                 cur_nm = meta['image'][ff]
#                 if cur_nm not in filenames_map:
#                     filenames_map[cur_nm] = [filenames_counter]
#                 else:
#                     filenames_map[cur_nm].append(filenames_counter)
#                 filenames_counter += 1

#             center = meta['center'].numpy()
#             scale = meta['scale'].numpy()
#             score = meta['score'].numpy()
#             num_images =  x.size(0)

#             preds, maxvals = get_final_preds(output.clone().cpu().numpy(), center, scale)
#             #preds, maxvals = get_final_preds(output, center, scale)

#             all_preds[idx:idx + num_images, :, 0:2] = preds[:, :, 0:2]
#             all_preds[idx:idx + num_images, :, 2:3] = maxvals
#             all_boxes[idx:idx + num_images, 0:2] = center[:, 0:2]
#             all_boxes[idx:idx + num_images, 2:4] = scale[:, 0:2]
#             all_boxes[idx:idx + num_images, 4] = np.prod(scale * 200, 1)
#             all_boxes[idx:idx + num_images, 5] = score
#             image_path.extend(meta['image'])
#             idx += num_images

#             # self._after_val_iter(meta["image"], preds, maxvals, config.OUTPUT_DIR, center, scale)

#             if i % 100 == 0:
#                 tqdm_desc = f'Epoch {epoch} [Loss: {losses.avg:.6f}] [Acc: {acc.avg:.3f}]'
#                 pbar.set_description(tqdm_desc)
  
#     name_values, perf_indicator = val_dataset.evaluate(config, all_preds, config.OUTPUT_DIR, all_boxes,
#                                                        filenames_map, filenames, imgnums)

#     # Log the validation summary
#     logger.info(f'Validation Summary: Epoch {epoch} Loss {losses.avg:.6f} Acc {acc.avg:.3f} AP Mean {perf_indicator:.3f}')

#     total_time = time.time() - end
#     logger.info(f'Val time: {total_time // 60:.0f} min {total_time % 60:.2f} sec')

#     # if name_values:
#     #     logger.info('AP per joint:')
#     #     for name, value in name_values.items():
#     #         logger.info(f'  {name}: {value:.1f}')

#     return name_values, perf_indicator, losses.avg, acc.avg  # AP mean





def validate(config, val_loader, val_dataset, model, criterion, output_dir, epoch, 
             device, distributed=False, rank=0, world_size=1):
    batch_time = AverageMeter()
    losses = AverageMeter()
    acc = AverageMeter()

    model.eval()
    if hasattr(model, 'module'):
        model.module.set_phase(VAL_PHASE)
    else:
        model.set_phase(VAL_PHASE)

    # Collect results locally on each GPU
    local_preds = []    # list of (N_i, num_joints, 3)
    local_boxes = []    # list of (N_i, 6)
    local_image_paths = []
    local_filenames_map = {}
    local_counter = 0

    pbar = tqdm(val_loader, desc=f'Epoch {epoch}', mininterval=5.0, leave=False, 
                disable=(rank != 0))

    with torch.no_grad():
        end = time.time()
        for i, (x, meta, target_heatmaps, target_heatmaps_weight) in enumerate(pbar):

            x = x.to(device, non_blocking=True)
            target_heatmaps = target_heatmaps.to(device, non_blocking=True)
            target_heatmaps_weight = target_heatmaps_weight.to(device, non_blocking=True)

            with autocast():
                output = model(x, meta)
                loss = criterion(output, target_heatmaps, target_heatmaps_weight)

            # _, avg_acc, cnt, _ = accuracy(output.detach().cpu().numpy(), 
            #                               target_heatmaps.detach().cpu().numpy())
            heatmaps_for_acc = output['heatmaps'] if isinstance(output, dict) else output
            _, avg_acc, cnt, _ = accuracy(heatmaps_for_acc.detach().cpu().numpy(), target_heatmaps.detach().cpu().numpy())


            acc.update(avg_acc, cnt)
            losses.update(loss.item(), x.size(0))

            center = meta['center'].numpy()
            scale = meta['scale'].numpy()
            score = meta['score'].numpy()
            num_images = x.size(0)

            # preds, maxvals = get_final_preds(output.clone().cpu().numpy(), center, scale)

            preds, maxvals = get_final_preds(heatmaps_for_acc.clone().cpu().numpy(), center, scale)

            # Concatenate into (num_images, num_joints, 3)
            pred_with_score = np.zeros((num_images, config.MODEL.NUM_JOINTS, 3), dtype=np.float32)
            pred_with_score[:, :, 0:2] = preds[:, :, 0:2]
            pred_with_score[:, :, 2:3] = maxvals
            local_preds.append(pred_with_score)

            # boxes: (num_images, 6)
            box_batch = np.zeros((num_images, 6), dtype=np.float32)
            box_batch[:, 0:2] = center[:, 0:2]
            box_batch[:, 2:4] = scale[:, 0:2]
            box_batch[:, 4] = np.prod(scale * 200, 1)
            box_batch[:, 5] = score
            local_boxes.append(box_batch)

            # filenames_map
            for ff in range(num_images):
                cur_nm = meta['image'][ff]
                if cur_nm not in local_filenames_map:
                    local_filenames_map[cur_nm] = [local_counter]
                else:
                    local_filenames_map[cur_nm].append(local_counter)
                local_counter += 1

            local_image_paths.extend(meta['image'])

            if i % 100 == 0 and rank == 0:
                tqdm_desc = f'Epoch {epoch} [Loss: {losses.avg:.6f}] [Acc: {acc.avg:.3f}]'
                pbar.set_description(tqdm_desc)

    # Concatenate all results from this GPU
    if len(local_preds) > 0:
        local_preds = np.concatenate(local_preds, axis=0)
        local_boxes = np.concatenate(local_boxes, axis=0)
    else:
        local_preds = np.zeros((0, config.MODEL.NUM_JOINTS, 3), dtype=np.float32)
        local_boxes = np.zeros((0, 6), dtype=np.float32)

    # ============ Gather distributed results on rank 0 ============
    if distributed:
        import pickle

        # Package all data from this GPU
        local_data = pickle.dumps({
            'preds': local_preds,
            'boxes': local_boxes,
            'filenames_map': local_filenames_map,
            'image_paths': local_image_paths,
        })

        local_size = torch.tensor([len(local_data)], dtype=torch.long, device=device)

        # Gather the data size from each GPU
        size_list = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(world_size)]
        dist.all_gather(size_list, local_size)

        max_size = max(s.item() for s in size_list)

        # Pad to equal sizes before all_gather
        local_padded = torch.zeros(max_size, dtype=torch.uint8, device=device)
        local_bytes = torch.tensor(list(local_data), dtype=torch.uint8, device=device)
        local_padded[:len(local_bytes)] = local_bytes

        gathered = [torch.zeros(max_size, dtype=torch.uint8, device=device) for _ in range(world_size)]
        dist.all_gather(gathered, local_padded)

        if rank == 0:
            # Merge results from all GPUs
            all_preds_list = []
            all_boxes_list = []
            merged_filenames_map = {}
            merged_image_paths = []
            global_offset = 0

            for g, s in zip(gathered, size_list):
                data = pickle.loads(g[:s.item()].cpu().numpy().tobytes())
                
                all_preds_list.append(data['preds'])
                all_boxes_list.append(data['boxes'])
                merged_image_paths.extend(data['image_paths'])

                # Merge filenames_map and apply the index offset
                for img_name, indices in data['filenames_map'].items():
                    shifted = [idx + global_offset for idx in indices]
                    if img_name not in merged_filenames_map:
                        merged_filenames_map[img_name] = shifted
                    else:
                        merged_filenames_map[img_name].extend(shifted)

                global_offset += len(data['preds'])

            all_preds = np.concatenate(all_preds_list, axis=0)
            all_boxes = np.concatenate(all_boxes_list, axis=0)
            filenames_map = merged_filenames_map
            image_path = merged_image_paths
        else:
            all_preds = None
            all_boxes = None
            filenames_map = None
            image_path = None
    else:
        # For a single GPU, use the local results directly
        all_preds = local_preds
        all_boxes = local_boxes
        filenames_map = local_filenames_map
        image_path = local_image_paths

    # Run evaluation on rank 0 only
    perf_indicator = 0.0
    name_values = {}
    if rank == 0:
        name_values, perf_indicator = val_dataset.evaluate(
            config, all_preds, config.OUTPUT_DIR, all_boxes,
            filenames_map, [], []
        )
        logger.info(f'Validation Summary: Epoch {epoch} Loss {losses.avg:.6f} '
                     f'Acc {acc.avg:.3f} AP Mean {perf_indicator:.3f}')

    total_time = time.time() - end
    logger.info(f'Val time: {total_time // 60:.0f} min {total_time % 60:.2f} sec')

    return name_values, perf_indicator, losses.avg, acc.avg

    
def _after_val_iter(self, image, preds_joints, preds_confidence, vis_output_dir, center, scale):
    cfg = self.cfg
    # prepare data
    coords = np.concatenate([preds_joints, preds_confidence], axis=-1)
    bboxes = []
    for index in range(len(center)):
        xyxy_bbox = cs2box(center[index], scale[index], pattern="xyxy")
        bboxes.append(xyxy_bbox)

    if cfg.DEBUG.VIS_SKELETON or cfg.DEBUG.VIS_BBOX:
        from .vis_helper import draw_skeleton_in_origin_image
        draw_skeleton_in_origin_image(image, coords, bboxes, vis_output_dir, vis_skeleton=cfg.DEBUG.VIS_SKELETON,
                                        vis_bbox=cfg.DEBUG.VIS_BBOX)

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0
