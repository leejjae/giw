import torch
import numpy as np
import torch.nn.functional as F
from sklearn.svm import OneClassSVM

activation = {}


def get_activation(name):
    def hook(model, input, output):
        activation[name] = output.detach()

    return hook


# extract latent representation of data
def get_feature(net, train_loader, val_loader):
    net.cpu()
    net.eval()
    index_val_list = []
    fe_val_list = []
    fe_tr_list = []

    for i, (val_image, val_labels, _, val_) in enumerate(val_loader):
        out_val = net(val_image)
        for fe_val in F.relu(activation['fc1']):
            val = fe_val.detach().cpu()
            norm = torch.norm(val) + 1e-6
            fe_val_list.append((val / norm).numpy())

        index_val_list.extend(val_.detach().cpu().numpy())

    for j, (image, labels, _, _) in enumerate(train_loader):
        out_train = net(image)
        for fe_tr in F.relu(activation['fc1']):
            tr = fe_tr.detach().cpu()
            norm = torch.norm(tr) + 1e-6
            fe_tr_list.append((tr / norm).numpy())

    return fe_tr_list, fe_val_list, index_val_list


# split validation data by one-class svm model

# CIFARv2 : gamma=3000, threshold=0.0000001
# CIFAR10c : gamma=3000, threshold=0.0000001
# Vector : gamma=1000, threshold=0.0001
# USPS : gamma=3000, threshold=0.000001
# SVHN : ???

def val_split(fe_tr, fe_val, index_val, gamma, threshold):
    clf = OneClassSVM(gamma=gamma).fit(fe_tr)
    w = clf.score_samples(fe_val)

    split_labels = []
    for i in w:
        # print(f'clf.score_samples: {i}')
        if i > threshold:
            split_labels.append(1)
        else:
            split_labels.append(0)

    alpha = np.count_nonzero(split_labels) / len(split_labels)
    val_dic = dict(zip(index_val, split_labels))
 
    return val_dic, alpha

def split_pu(x,y, net):
    x_p = x[y==1]
    x_u = x[y==0]
    z_p = net(x_p)
    z_u = net(x_u)

    return z_p, z_u