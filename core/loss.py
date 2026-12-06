import torch.nn as nn


class JointsMSELoss(nn.Module):
    def __init__(self, use_target_weight):
        super(JointsMSELoss, self).__init__()
        self.criterion = nn.MSELoss(reduction='mean')
        # self.criterion = nn.MSELoss(reduction='elementwise_mean')
        self.use_target_weight = use_target_weight

    def forward(self, output, target, target_weight, effective_num_joints: int = None):
        batch_size = output.size(0)
        num_joints = output.size(1)
        heatmaps_pred = output.reshape((batch_size, num_joints, -1)).split(1, 1)
        heatmaps_gt = target.reshape((batch_size, num_joints, -1)).split(1, 1)
        loss = 0

        for idx in range(num_joints):
            heatmap_pred = heatmaps_pred[idx].squeeze()
            heatmap_gt = heatmaps_gt[idx].squeeze()
            if self.use_target_weight:
                loss += self.criterion(heatmap_pred.mul(target_weight[:, idx]), heatmap_gt.mul(target_weight[:, idx]))
            else:
                loss += self.criterion(heatmap_pred, heatmap_gt)

        return loss / num_joints


class ReliaPoseLoss(nn.Module):
    """Main heatmap MSE plus auxiliary supervision for the center-frame head."""

    def __init__(self, use_target_weight=True, lambda_aux=0.3):
        super().__init__()
        self.criterion = nn.MSELoss(reduction="mean")
        self.use_target_weight = use_target_weight
        self.lambda_aux = lambda_aux

    def _compute_joints_mse(self, predicted_heatmaps, target_heatmaps, target_weight):
        batch_size = predicted_heatmaps.size(0)
        num_joints = predicted_heatmaps.size(1)
        predicted_joints = predicted_heatmaps.reshape(batch_size, num_joints, -1).split(1, 1)
        target_joints = target_heatmaps.reshape(batch_size, num_joints, -1).split(1, 1)

        loss = 0
        for joint_idx in range(num_joints):
            predicted_joint = predicted_joints[joint_idx].squeeze()
            target_joint = target_joints[joint_idx].squeeze()
            if self.use_target_weight:
                weight = target_weight[:, joint_idx]
                loss += self.criterion(predicted_joint * weight, target_joint * weight)
            else:
                loss += self.criterion(predicted_joint, target_joint)
        return loss / num_joints

    def forward(self, output, target, target_weight):
        heatmaps = output["heatmaps"]
        init_heatmaps = output["init_heatmaps"]

        main_loss = self._compute_joints_mse(heatmaps, target, target_weight)
        target_idx = init_heatmaps.shape[1] // 2
        target_init_heatmaps = init_heatmaps[:, target_idx]
        auxiliary_loss = self._compute_joints_mse(
            target_init_heatmaps, target, target_weight
        )

        return main_loss + self.lambda_aux * auxiliary_loss

