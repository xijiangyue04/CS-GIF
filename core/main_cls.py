
from __future__ import print_function
import os
import argparse
import copy
import json
import shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR
from data import ModelNet40, ModelNet40Holdout, ScanObjectNN, ScanObjectNNHoldout
from models.curvenet_cls import CurveNet
import numpy as np
from torch.utils.data import DataLoader
from util import cal_loss, IOStream
import sklearn.metrics as metrics


DATASET_CONFIG = {
    'modelnet40': (ModelNet40, 40),
    'scanobjectnn': (ScanObjectNN, 15),
}


class ModelEMA:
    """Average floating-point parameters and buffers after each optimizer step."""
    def __init__(self, model, decay=0.999):
        if not 0 <= decay < 1:
            raise ValueError('ema_decay must be in [0, 1)')
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        current = model.state_dict()
        for name, value in self.model.state_dict().items():
            if torch.is_floating_point(value):
                value.mul_(self.decay).add_(current[name], alpha=1 - self.decay)
            else:
                value.copy_(current[name])


@torch.no_grad()
def voting_probabilities(model, data, num_votes=1):
    if num_votes < 1:
        raise ValueError('num_votes must be at least 1')
    prob_sum = None
    for vote_idx in range(num_votes):
        if vote_idx == 0:
            data_aug = data
        else:
            # Match ema_voting.py: one isotropic scale per sample, in [0.87, 1.15).
            scales = 0.87 + (1.15 - 0.87) * torch.rand(
                data.size(0), 1, 1, device=data.device, dtype=data.dtype)
            data_aug = data * scales
        prob = F.softmax(model(data_aug), dim=1)
        prob_sum = prob if prob_sum is None else prob_sum + prob
    return prob_sum / num_votes


def _init_():
    # fix random seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    torch.set_printoptions(10)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(seed)

    # prepare file structures
    if not os.path.exists('../checkpoints'):
        os.makedirs('../checkpoints')
    if not os.path.exists('../checkpoints/'+args.exp_name):
        os.makedirs('../checkpoints/'+args.exp_name)
    if not os.path.exists('../checkpoints/'+args.exp_name+'/'+'models'):
        os.makedirs('../checkpoints/'+args.exp_name+'/'+'models')
    os.system('cp main_cls.py ../checkpoints/'+args.exp_name+'/main_cls.py.backup')
    os.system('cp models/curvenet_cls.py ../checkpoints/'+args.exp_name+'/curvenet_cls.py.backup')


def classification_dataset(args, partition):
    if args.val_split:
        holdout_class = {'modelnet40': ModelNet40Holdout, 'scanobjectnn': ScanObjectNNHoldout}[args.dataset]
        return holdout_class(args.num_points, partition, args.val_split, args.split_seed)
    return DATASET_CONFIG[args.dataset][0](partition=partition, num_points=args.num_points)


def validate_holdout_protocol(args):
    if args.val_split:
        if args.dataset not in DATASET_CONFIG:
            raise ValueError('--val_split supports ModelNet40 and ScanObjectNN only')
        if args.use_ema or args.num_votes != 1:
            raise ValueError('The holdout protocol uses neither EMA nor voting')
        if not args.eval and args.model_path:
            raise ValueError('The holdout experiment must train from scratch')

def train(args, io):
    validate_holdout_protocol(args)
    dataset_class, num_classes = DATASET_CONFIG[args.dataset]
    train_dataset = classification_dataset(args, 'train')
    selection_partition = 'val' if args.val_split else 'test'
    selection_dataset = classification_dataset(args, selection_partition)
    io.cprint('Samples: train=%d, %s=%d; checkpoint selection: %s OA' % (
        len(train_dataset), selection_partition, len(selection_dataset), selection_partition))
    if args.val_split:
        shutil.copyfile(args.val_split, '../checkpoints/%s/split_manifest.json' % args.exp_name)
    train_loader = DataLoader(train_dataset, num_workers=8,
                              batch_size=args.batch_size, shuffle=True, drop_last=True)
    selection_loader = DataLoader(selection_dataset, num_workers=8,
                             batch_size=args.test_batch_size, shuffle=False, drop_last=False)

    device = torch.device("cuda" if args.cuda else "cpu")
    io.cprint("Let's use" + str(torch.cuda.device_count()) + "GPUs!")
    
    # create model
    model = CurveNet(num_classes=num_classes).to(device)
    model = nn.DataParallel(model)

    if args.model_path:
        checkpoint_dir = os.path.realpath('../checkpoints/' + args.exp_name + '/models')
        if os.path.dirname(os.path.realpath(args.model_path)) == checkpoint_dir:
            raise ValueError('Use a new exp_name when finetuning to preserve the source checkpoint')
        model.load_state_dict(torch.load(args.model_path, map_location=device, weights_only=True))
        io.cprint('Finetune from: %s (new optimizer and scheduler)' % args.model_path)
    ema = ModelEMA(model, args.ema_decay) if args.use_ema else None
    if ema is not None:
        io.cprint('EMA decay: %.6f; validation uses EMA with one pass; save model_ema.t7' % args.ema_decay)

    if args.use_sgd:
        io.cprint("Use SGD")
        opt = optim.SGD(model.parameters(), lr=args.lr*100, momentum=args.momentum, weight_decay=1e-4)
    else:
        io.cprint("Use Adam")
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    if args.scheduler == 'cos':
        scheduler = CosineAnnealingLR(opt, args.epochs, eta_min=1e-3)
    elif args.scheduler == 'step':
        scheduler = MultiStepLR(opt, [120, 160], gamma=0.1)
    
    criterion = cal_loss

    best_selection_acc = 0
    for epoch in range(args.epochs):
        ####################
        # Train
        ####################
        train_loss = 0.0
        count = 0.0
        model.train()
        train_pred = []
        train_true = []
        for data, label in train_loader:
            data, label = data.to(device), label.to(device).view(-1)
            data = data.permute(0, 2, 1)
            batch_size = data.size()[0]
            opt.zero_grad()
            logits = model(data)
            loss = criterion(logits, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
            if ema is not None:
                ema.update(model)
            preds = logits.max(dim=1)[1]
            count += batch_size
            train_loss += loss.item() * batch_size
            train_true.append(label.cpu().numpy())
            train_pred.append(preds.detach().cpu().numpy())
        if args.scheduler == 'cos':
            scheduler.step()
        elif args.scheduler == 'step':
            if opt.param_groups[0]['lr'] > 1e-5:
                scheduler.step()
            if opt.param_groups[0]['lr'] < 1e-5:
                for param_group in opt.param_groups:
                    param_group['lr'] = 1e-5

        train_true = np.concatenate(train_true)
        train_pred = np.concatenate(train_pred)
        outstr = 'Train %d, loss: %.6f, train acc: %.6f' % (epoch, train_loss*1.0/count,
                                                                metrics.accuracy_score(
                                                                    train_true, train_pred))
        io.cprint(outstr)

        ####################
        # Validation (or legacy test-based selection)
        ####################
        selection_loss = 0.0
        count = 0.0
        model.eval()
        eval_model = ema.model if ema is not None else model
        selection_pred = []
        selection_true = []
        for data, label in selection_loader:
            data, label = data.to(device), label.to(device).view(-1)
            data = data.permute(0, 2, 1)
            batch_size = data.size()[0]
            with torch.no_grad():
                logits = eval_model(data)
                loss = criterion(logits, label)
            preds = logits.max(dim=1)[1]
            count += batch_size
            selection_loss += loss.item() * batch_size
            selection_true.append(label.cpu().numpy())
            selection_pred.append(preds.detach().cpu().numpy())
        selection_true = np.concatenate(selection_true)
        selection_pred = np.concatenate(selection_pred)
        selection_acc = metrics.accuracy_score(selection_true, selection_pred)
        outstr = '%s %d, loss: %.6f, %s acc: %.6f' % (
            selection_partition.capitalize(), epoch, selection_loss*1.0/count, selection_partition, selection_acc)
        io.cprint(outstr)
        if selection_acc >= best_selection_acc:
            best_selection_acc = selection_acc
            filename = 'model_ema.t7' if ema is not None else 'model.t7'
            torch.save(eval_model.state_dict(), '../checkpoints/%s/models/%s' % (args.exp_name, filename))
            if args.val_split:
                with open('../checkpoints/%s/best_checkpoint.json' % args.exp_name, 'w') as f:
                    json.dump({'epoch_zero_based': epoch, 'epoch': epoch + 1,
                               'selection_metric': 'val_oa', 'val_oa': float(selection_acc),
                               'val_loss': float(selection_loss / count), 'seed': args.seed,
                               'split_seed': args.split_seed, 'checkpoint': 'models/' + filename,
                               'ema': False, 'voting': False}, f, indent=2)
        io.cprint('best: %.3f' % best_selection_acc)

def test(args, io):
    validate_holdout_protocol(args)
    dataset_class, num_classes = DATASET_CONFIG[args.dataset]
    test_loader = DataLoader(classification_dataset(args, 'test'),
                             batch_size=args.test_batch_size, shuffle=False, drop_last=False)

    device = torch.device("cuda" if args.cuda else "cpu")

    #Try to load models
    model = CurveNet(num_classes=num_classes).to(device)
    model = nn.DataParallel(model)
    model.load_state_dict(torch.load(args.model_path, map_location=device, weights_only=True))
    io.cprint('Evaluate checkpoint: %s; votes: %d' % (args.model_path, args.num_votes))

    model = model.eval()
    test_acc = 0.0
    count = 0.0
    test_true = []
    test_pred = []
    for data, label in test_loader:

        data, label = data.to(device), label.to(device).view(-1)
        data = data.permute(0, 2, 1)
        batch_size = data.size()[0]
        with torch.no_grad():
            if args.num_votes == 1:
                preds = model(data).max(dim=1)[1]
            else:
                probabilities = voting_probabilities(model, data, args.num_votes)
                preds = probabilities.max(dim=1)[1]
        test_true.append(label.cpu().numpy())
        test_pred.append(preds.detach().cpu().numpy())
    test_true = np.concatenate(test_true)
    test_pred = np.concatenate(test_pred)
    test_acc = metrics.accuracy_score(test_true, test_pred)
    outstr = 'Test :: test acc: %.6f'%(test_acc)
    io.cprint(outstr)
    if args.val_split:
        with open('../checkpoints/%s/test_result.json' % args.exp_name, 'w') as f:
            json.dump({'test_oa': float(test_acc), 'test_samples': len(test_true),
                       'checkpoint': os.path.abspath(args.model_path),
                       'selection_metric': 'val_oa', 'seed': args.seed,
                       'ema': False, 'voting': False}, f, indent=2)


if __name__ == "__main__":
    # Training settings
    parser = argparse.ArgumentParser(description='Point Cloud Recognition')
    parser.add_argument('--exp_name', type=str, default='exp', metavar='N',
                        help='Name of the experiment')
    parser.add_argument('--dataset', type=str, default='modelnet40', metavar='N',
                        choices=['modelnet40', 'scanobjectnn'])
    parser.add_argument('--batch_size', type=int, default=32, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--test_batch_size', type=int, default=16, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--epochs', type=int, default=200, metavar='N',
                        help='number of episode to train ')
    parser.add_argument('--use_sgd', type=bool, default=True,
                        help='Use SGD')
    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='learning rate (default: 0.001, 0.1 if using sgd)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--scheduler', type=str, default='cos', metavar='N',
                        choices=['cos', 'step'],
                        help='Scheduler to use, [cos, step]')
    parser.add_argument('--no_cuda', type=bool, default=False,
                        help='enables CUDA training')
    parser.add_argument('--eval', type=bool,  default=False,
                        help='evaluate the model')
    parser.add_argument('--num_points', type=int, default=1024,
                        help='num of points to use')
    parser.add_argument('--model_path', type=str, default='', metavar='N',
                        help='Checkpoint for evaluation or weight initialization for finetuning')
    parser.add_argument('--use_ema', action='store_true',
                        help='Use EMA for training-time validation and best checkpoint saving')
    parser.add_argument('--ema_decay', type=float, default=0.999,
                        help='EMA decay; initialized from model_path when provided')
    parser.add_argument('--num_votes', type=int, default=1,
                        help='Scale voting passes in standalone evaluation only')
    parser.add_argument('--seed', type=int, default=None,
                        help='Optional reproducible seed; default remains random')
    parser.add_argument('--val_split', type=str, default='',
                        help='Persisted stratified 90/10 train/val split; selects checkpoints on val OA')
    parser.add_argument('--split_seed', type=int, default=2026,
                        help='Seed for the fixed stratified train/val split')
    args = parser.parse_args()
    try:
        validate_holdout_protocol(args)
    except ValueError as exc:
        parser.error(str(exc))
    if not 0 <= args.ema_decay < 1:
        parser.error('--ema_decay must be in [0, 1)')
    if args.num_votes < 1:
        parser.error('--num_votes must be at least 1')
    if args.eval and not args.model_path:
        parser.error('--eval requires --model_path')
    if not args.eval and args.num_votes != 1:
        parser.error('--num_votes is only used with --eval=True; training validates with one pass')
    if not args.eval and args.model_path:
        target_dir = os.path.realpath('../checkpoints/' + args.exp_name + '/models')
        if os.path.dirname(os.path.realpath(args.model_path)) == target_dir:
            parser.error('Use a new --exp_name to preserve the source experiment')

    seed = args.seed if args.seed is not None else np.random.randint(1, 10000)
    args.seed = int(seed)

    _init_()

    if args.eval:
        io = IOStream('../checkpoints/' + args.exp_name + '/eval.log')
    else:
        io = IOStream('../checkpoints/' + args.exp_name + '/run.log')
    io.cprint(str(args))
    io.cprint('random seed is: ' + str(seed))
    
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    
    if args.cuda:
        io.cprint(
            'Using GPU : ' + str(torch.cuda.current_device()) + ' from ' + str(torch.cuda.device_count()) + ' devices')
    else:
        io.cprint('Using CPU')

    if not args.eval:
        train(args, io)
    else:
        with torch.no_grad():
            test(args, io)
