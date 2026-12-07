import copy
import torch
from models.dpba import set_dpba_phase
from models.cifa import set_cifa_phase
from enum import Enum


class MovingAvg:
    def __init__(self, network, ema=False, sma_start_iter=100):
        if sma_start_iter < 1:
            raise ValueError("sma_start_iter must be a positive update number")
        self.network = network
        self.network_sma = copy.deepcopy(network)
        self.sma_start_iter = sma_start_iter
        self.global_iter = 0
        self.sma_count = 0
        self.ema = ema

    @torch.no_grad()
    def update_sma(self):
        online = self.network.module if isinstance(self.network, torch.nn.DataParallel) else self.network
        head = getattr(online, "dpba_head", None)
        if head is not None:
            set_dpba_phase(self.network_sma, "finetune" if bool(head.dpba_active) else "warmup")
        cifa = getattr(online, "cifa_head", None)
        if cifa is not None:
            set_cifa_phase(self.network_sma, "finetune" if bool(cifa.cifa_active) else "warmup")
        self.global_iter += 1
        averaging = self.ema and self.global_iter >= self.sma_start_iter
        if averaging:
            self.sma_count += 1
        for current, average in zip(
            self.network.parameters(), self.network_sma.parameters()
        ):
            if not averaging or self.sma_count == 1:
                average.copy_(current)
            else:
                average.add_(current - average, alpha=1.0 / self.sma_count)

    def checkpoint_metadata(self):
        return {
            "enabled": self.ema,
            "start_update": self.sma_start_iter,
            "completed_updates": self.global_iter,
            "samples": self.sma_count,
        }


class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, name, fmt=":f", summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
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
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return fmtstr.format(**self.__dict__)

    def summary(self):
        fmtstr = ""
        if self.summary_type is Summary.NONE:
            fmtstr = ""
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = "{name} {avg:.3f}"
        elif self.summary_type is Summary.SUM:
            fmtstr = "{name} {sum:.3f}"
        elif self.summary_type is Summary.COUNT:
            fmtstr = "{name} {count:.3f}"
        else:
            raise ValueError("invalid summary type %r" % self.summary_type)

        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print("\t".join(entries))

    def display_summary(self):
        entries = [" *"]
        entries += [meter.summary() for meter in self.meters]
        print(" ".join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = "{:" + str(num_digits) + "d}"
        return "[" + fmt + "/" + fmt.format(num_batches) + "]"


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].contiguous().view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res
