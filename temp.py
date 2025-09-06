import os
import torch
import random
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt

from giw.dataloader_bert import *
from model_giw import VectorNet, MNISTNet, CIFARNet
from loss_giw import PUloss
from kmm import kmm
from utils_giw import *



parser = argparse.ArgumentParser()
parser.add_argument('--lr', type=float, default=0.0005, help='learning rate')
parser.add_argument('--step', type=float, default=100, help='period of learning rate decay')
parser.add_argument('--gamma', type=float, default=0.1, help='multiplicative factor of learning rate decay')
parser.add_argument('--wd', type=float, default=0.002, help='weight decay')
parser.add_argument('--bs', type=int, default=256, help='batch size for training data')
parser.add_argument('--num_epoch', type=int, default=400, help='total number of training epoch')
parser.add_argument('--seed', type=int, default=42, help='random seed')
parser.add_argument('--train_dataset', type=str, default = 'cifar')
parser.add_argument('--test_dataset', type=str, default = 'cifarv2')
args = parser.parse_args()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_model(dim = None):
    net = CIFARNet()
    if torch.cuda.is_available():
        net.cuda()

    puloss = PUloss(prior=0.5)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=args.step, gamma=args.gamma)

    return puloss, net, opt, scheduler


def to_cuda(x):
    if torch.cuda.is_available():
        x = x.cuda()
    return x


def main():
    set_seed(args.seed) 

    data_magner = DataManager(train_dataset=args.train_dataset, test_dataset=args.test_dataset)
    train_loader, valid_loader, test_loader = data_magner.get_data()

    # define the model, optimizer, and lr decay scheduler
    puloss, net, opt, scheduler = build_model()
    

    # pre-train the model
    for epoch in range(100):
        test_acc_tmp = []
        train_loss = 0.0
        for i, (x_tr, _, y_tr, _) in enumerate(train_loader):
            net.cuda()
            net.train()
            x_tr, y_tr = to_cuda(x_tr), to_cuda(y_tr)

            z_p_tr, z_u_tr = split_pu(x_tr, y_tr, net)
            risk = puloss(z_p_tr, z_u_tr)

            train_loss += risk.item()
            opt.zero_grad()
            risk.backward()
            opt.step()


        net.eval()
        # test acc
        for itr, (x_te, y_te_true, _, _) in enumerate(test_loader):
            x_te, y_te_true = to_cuda(x_te), to_cuda(y_te_true)
            test_correct = 0
            test_total = 0

            z_te = net(x_te)
            pred_te = torch.sign(z_te).view(-1)
            test_total += y_te_true.size(0)

            test_correct += (pred_te == y_te_true).sum().item()
            test_accuracy = test_correct / test_total
           
            test_acc_tmp.append(test_accuracy)
        
        train_total_loss = train_loss/len(train_loader)
        test_accuracy_mean = np.mean(test_acc_tmp)

        print(f'epoch : {epoch+1}')
        print(f"train_loss: {train_total_loss:.3f}")
        print(f"test accuracy mean is, {test_accuracy_mean:.3f}")


if __name__ == '__main__':
    main()