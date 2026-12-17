import os
import pickle
import torch
from torch import nn

def normalize(x):
    return (x - x.min()) / (x.max() - x.min())

def cosh(x, clamp=15):
    return x.clamp(-clamp, clamp).cosh()

def sinh(x, clamp=15):
    return x.clamp(-clamp, clamp).sinh()

def tanh(x, clamp=15):
    return x.clamp(-clamp, clamp).tanh()

def arcosh(x):
    return Arcosh.apply(x)

def artanh(x):
    return Artanh.apply(x)

class Artanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.clamp(-1 + 1e-15, 1 - 1e-15)
        ctx.save_for_backward(x)
        z = x.double()
        return (torch.log_(1 + z).sub_(torch.log_(1 - z))).mul_(0.5).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        return grad_output / (1 - input ** 2)
    
class Arcosh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.clamp(min=1.0 + 1e-15)
        ctx.save_for_backward(x)
        z = x.double()
        return (z + torch.sqrt_(z.pow(2) - 1)).clamp_min_(1e-15).log_().to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        return grad_output / (input ** 2 - 1) ** 0.5

def create_dir(dir_list):
    assert  isinstance(dir_list, list) == True
    for d in dir_list:
        if not os.path.exists(d):
            os.makedirs(d)

def save_model_dict(model, model_dir, msg):
    model_path = os.path.join(model_dir, msg + '.pt')
    torch.save(model.state_dict(), model_path)
    print("model has been saved to %s." % (model_path))

def load_model_dict(model, ckpt):
    model.load_state_dict(torch.load(ckpt))

def del_file(path):
    for i in os.listdir(path):
        path_file = os.path.join(path,i)  
        if os.path.isfile(path_file):
            os.remove(path_file)
        else:
            del_file(path_file)

def write_pickle(filename, obj):
    with open(filename, 'wb') as f:
        pickle.dump(obj, f)

def read_pickle(filename):
    with open(filename, 'rb') as f:
        obj = pickle.load(f)
    return obj

class BestMeter(object):
    """Computes and stores the best value"""

    def __init__(self, best_type):
        self.best_type = best_type  
        self.count = 0      
        self.reset()

    def reset(self):
        if self.best_type == 'min':
            self.best = float('inf')
        else:
            self.best = -float('inf')

    def update(self, best):
        self.best = best
        self.count = 0

    def get_best(self):
        return self.best

    def counter(self):
        self.count += 1
        return self.count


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

    def get_average(self):
        self.avg = self.sum / (self.count + 1e-12)

        return self.avg

class AttentionPooling(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(AttentionPooling, self).__init__()
        self.attn = nn.Linear(input_dim, 1)
        self.softmax = nn.Softmax(dim=1)
        self.proj = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        # x: [batch, N, input_dim]
        attn_weights = self.softmax(self.attn(x))  # [batch, N, 1]
        weighted_x = x * attn_weights  # [batch, N, input_dim]
        summed_x = weighted_x.sum(dim=1)  # [batch, input_dim]
        return self.proj(summed_x)  # [batch, output_dim]


def masked_mean_pool(x, mask):

    # Expand mask to match feature dimensions
    mask = mask.unsqueeze(-1).float()  # [batch_size, max_num_nodes, 1]

    # Apply mask
    masked_x = x * mask  # Zero out padded nodes

    # Sum over nodes
    summed_x = masked_x.sum(dim=1)  # [batch_size, features]

    # Count of valid nodes per graph
    valid_counts = mask.sum(dim=1).clamp(min=1)  # [batch_size, 1]

    # Compute mean
    mean_x = summed_x / valid_counts  # [batch_size, features]

    return mean_x