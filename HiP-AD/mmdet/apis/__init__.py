import mmcv
import torch

from mmcv.utils import set_random_seed


def train_detector(*args, **kwargs):
    from projects.mmdet3d_plugin.apis.mmdet_train import custom_train_detector

    return custom_train_detector(*args, **kwargs)


def single_gpu_test(model, data_loader, show=False, out_dir=None, show_score_thr=0.3):
    del show, out_dir, show_score_thr

    model.eval()
    results = []
    dataset = data_loader.dataset
    prog_bar = mmcv.ProgressBar(len(dataset))

    for data in data_loader:
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)

        if isinstance(result, dict) and "bbox_results" in result:
            batch_results = result["bbox_results"]
        else:
            batch_results = result

        batch_size = len(batch_results)
        results.extend(batch_results)
        for _ in range(batch_size):
            prog_bar.update()

    return results


def multi_gpu_test(*args, **kwargs):
    from projects.mmdet3d_plugin.apis.test import custom_multi_gpu_test

    return custom_multi_gpu_test(*args, **kwargs)


__all__ = [
    "multi_gpu_test",
    "set_random_seed",
    "single_gpu_test",
    "train_detector",
]
