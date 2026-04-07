from mmcv.models.losses import *  # noqa: F401,F403
from mmcv.models.losses import l1_loss, smooth_l1_loss
from mmcv.models.losses.utils import weighted_loss

__all__ = ["l1_loss", "smooth_l1_loss", "weighted_loss"]
