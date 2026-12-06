import logging
import torch.optim as optim

logger = logging.getLogger(__name__)


class Optimizer:
    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg

    def get_optimizer(self):
        optimizer_name = self.cfg.TRAIN.OPTIMIZER
        lr = self.cfg.TRAIN.LR
        backbone_lr = self.cfg.TRAIN.BACKBONE_LR  # Learning rate for backbone
        weight_decay = self.cfg.TRAIN.WEIGHT_DECAY
        betas = self.cfg.TRAIN.BETAS

        # Separate parameters for the backbone and the other layers
        backbone_params = []
        other_params = []

        for name, param in self.model.named_parameters():
            if 'backbone' in name:  # Assuming 'backbone' is part of the name of the backbone parameters
                backbone_params.append(param)
            else:
                other_params.append(param)

        # Define the optimizer with differential learning rates
        param_groups = [
            {'params': backbone_params, 'lr': backbone_lr},
            {'params': other_params, 'lr': lr}
        ]

        if lr != backbone_lr:
            logger.info(f"Learning rate for backbone: {backbone_lr}")
            logger.info(f"Learning rate for other layers: {lr}")
        else:
            logger.info(f"Learning rate: {lr}")
            
        if optimizer_name == 'adam':
            return optim.Adam(param_groups, weight_decay=weight_decay, betas=betas)
        elif optimizer_name == 'adamw':
            return optim.AdamW(param_groups, weight_decay=weight_decay, betas=betas)
        else:
            raise ValueError(f"Unsupported optimizer type: {optimizer_name}")   


    
