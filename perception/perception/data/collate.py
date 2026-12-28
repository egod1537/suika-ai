from torch.utils.data import default_collate


def batch_to(batch, device):
    if isinstance(batch, dict):
        return {k: batch_to(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return tuple(batch_to(v, device) for v in batch)
    return batch.to(device)


def collate(samples):
    return default_collate(samples)
