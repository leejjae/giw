import os
import random
import gzip
import scipy.io
from tqdm import tqdm
from typing import Dict
from typing import List

import numpy as np 
import pandas as pd
import torch
import openml
import torch.nn.functional as F
from io import StringIO
from PIL import Image
from libsvmdata import fetch_libsvm

from transformers import AutoTokenizer, AutoModel
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import datasets, transforms
from torchvision.transforms.functional import to_pil_image

from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import LabelEncoder

# device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

root_dir = os.path.join(os.path.dirname(__file__), '../data/')
binary_class_mapping = {
    'banana':{'pos_classes': [1], 'neg_classes':[0]},
    'susy':{'pos_classes': [1], 'neg_classes':[0]},
    'ijcnn1':{'pos_classes': [1], 'neg_classes':[-1]},
    'a9a':{'pos_classes': [1], 'neg_classes':[-1]},
    'comp_rec':{'pos_classes': [0,1,2,3,4], 'neg_classes':[5,6,7,8]},
    'comp_sci':{'pos_classes': [0,1,2,3,4], 'neg_classes':[5,6,7,8]},
    'comp_talk':{'pos_classes': [0,1,2,3,4], 'neg_classes':[5,6,7,8]},
    'mnist': {'pos_classes': [0,2,4,6,8], 'neg_classes':[1,3,5,7,9]},
    'cifar': {'pos_classes': [0,1,8,9], 'neg_classes': [2,3,4,5,6,7]},
    'svhn':  {'pos_classes': [0,2,4,6,8], 'neg_classes': [1,3,5,7,9]},
    'usps':  {'pos_classes': [0,2,4,6,8], 'neg_classes': [1,3,5,7,9]},
    'cifarv2':{'pos_classes':[0,1,8,9], 'neg_classes': [2,3,4,5,6,7]},
    'cifar10c':{'pos_classes':[0,1,8,9], 'neg_classes': [2,3,4,5,6,7]}
}

class DataManager:
    def __init__(self,
                 train_dataset,
                 test_dataset,
                 num_labeled=1000,
                 num_unlabeled=5000,
                 prior=0.5,
                 device=None):
        
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.train_batch_size = 256
        self.test_batch_size = 256
        self.device = device

        ## attributes specific to dataset
        self.num_labeled = num_labeled
        self.num_unlabeled = num_unlabeled
        self.dataset_prior = prior
        self.neg_classes, self.pos_classes = None, None  # PU specific
        self.num_classes = None
        self.num_channels, self.height, self.width = None, None, None
        self.tr_dataset, self.te_dataset = None, None
        self.sv_transform, self.mv_transform, self.basic_transform = None, None, None

        
        self.dataset_map = {
            'banana': BinaryBanana,
            'susy': BinarySusy,
            'ijcnn1': BinaryIJCNN1,
            'a9a': BinaryA9A,
            'comp_rec': BinaryCompRec,
            'comp_sci': BinaryCompSci,
            'comp_talk': BinaryCompTalk,
            'mnist': BinaryMNIST,     
            "svhn" : BinarySVHN,      
            'usps' : BinaryUSPS,      
            'cifar': BinaryCIFAR10,  
            'cifarv2': BinaryCIFAR10v2,
            'cifar10c' : BinaryCIFAR10C,
        }
    
   
    def get_transforms(self):

        ## TRAIN DATA
        if self.train_dataset == 'cifar': 
            # update dataset attributes
            mean, std = [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]
            basic_transform = transforms.Compose([
                 transforms.ToPILImage(),
                 transforms.ToTensor(),
                 transforms.Normalize(mean=mean, std=std)
            ])
            tr_transform = basic_transform

        elif self.train_dataset == 'mnist':
            mean, std = (0.5,), (0.5,)
            basic_transform = transforms.Compose([
                 transforms.ToTensor(),
                 transforms.Normalize(mean=mean, std=std)
            ])
            tr_transform = basic_transform
        else:
             raise NotImplementedError
        

        if self.test_dataset == 'usps': # origin: 1 x 16 x 16 ==> 1 x 28 x 28
            mean, std = (0.1703,), (0.3946,)
            model_ip_shape = 28
            basic_transform = transforms.Compose([
                 transforms.Resize(model_ip_shape),
                 transforms.ToTensor(),
                 transforms.Normalize(mean=mean, std=std)
            ])
            te_transform = basic_transform

        elif self.test_dataset == 'svhn': # origin: 3 x 32 x 32 ==> 1 x 28 x 28
            mean, std = (0.5,), (0.5,)
            model_ip_shape=28

            basic_transform = transforms.Compose([
                 transforms.Grayscale(num_output_channels=1),
                 transforms.Resize(model_ip_shape),
                 transforms.ToTensor(),
                 transforms.Normalize(mean=mean, std=std)
            ])
            te_transform = basic_transform

        elif self.test_dataset =='cifarv2':
            mean, std = [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]
            model_ip_shape = 32
            basic_transform = transforms.Compose([
                 transforms.ToTensor(),
                 transforms.Normalize(mean=mean, std=std)
            ])
            te_transform = basic_transform

        elif self.test_dataset =='cifar10c':
            mean, std = [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]
            model_ip_shape = 32
            basic_transform = transforms.Compose([
                 transforms.ToTensor(),
                 transforms.Normalize(mean=mean, std=std)
            ])
            te_transform = basic_transform
        
        else:
            pass

        return tr_transform, te_transform
        


    def get_data(self):

        train_dataset = self.train_dataset
        test_dataset = self.test_dataset


        self.tr_pos_class = binary_class_mapping[train_dataset]['pos_classes']
        self.tr_neg_class = binary_class_mapping[train_dataset]['neg_classes']

        self.te_pos_class = binary_class_mapping[test_dataset]['pos_classes']
        self.te_neg_class = binary_class_mapping[test_dataset]['neg_classes']

        if train_dataset in ['mnist', 'cifar']:
            dataset_train = self.dataset_map[train_dataset](
                pos_class = self.tr_pos_class,
                neg_class = self.tr_neg_class,
                num_labeled = self.num_labeled,
                num_unlabeled = self.num_unlabeled,
                prior = self.dataset_prior
            )
        else:
            dataset_train = self.dataset_map[train_dataset](
                pos_class = self.tr_pos_class,
                neg_class = self.tr_neg_class,
                num_labeled = self.num_labeled,
                num_unlabeled = self.num_unlabeled,
                prior = self.dataset_prior,
                train=True,
                device=self.device
            )

        train_indices, val_indices = train_test_split(
        np.arange(len(dataset_train)),
        test_size=0.2,
        shuffle=True
    )
    
        dataset_val = torch.utils.data.Subset(dataset_train, val_indices)
        dataset_train = torch.utils.data.Subset(dataset_train, train_indices)

        # Test Data => covariate shift
        if test_dataset =='cifarv2':
            npz_path = os.path.join(root_dir, f'cifar10v2/cifar102_train.npz')
            dataset_test = self.dataset_map[test_dataset](
                 npz_file = npz_path,
                 pos_class = self.te_pos_class,
                 neg_class = self.te_neg_class,
                 num_labeled = 0,
                 num_unlabeled = self.num_unlabeled,
                 prior = self.dataset_prior
            )
        elif test_dataset == 'cifar10c':
             npz_path = os.path.join(root_dir, f'cifar10_data/cifar10-C')
             dataset_test = self.dataset_map[test_dataset](
                 pos_class = self.te_pos_class,
                 neg_class = self.te_neg_class,
                 num_labeled = 0,
                 num_unlabeled = self.num_unlabeled,
                 prior = self.dataset_prior
            )

        elif test_dataset in ['svhn', 'usps']:
             dataset_test = self.dataset_map[test_dataset](
                pos_class = self.te_pos_class,
                neg_class = self.te_neg_class,
                num_labeled = 0,
                 num_unlabeled = self.num_unlabeled,
                prior = self.dataset_prior
             )
        
        elif test_dataset in ['comp_rec','comp_sci','comp_talk']:
            dataset_test = self.dataset_map[test_dataset](
                 pos_class = self.te_pos_class,
                 neg_class = self.te_neg_class,
                 num_labeled = 0,
                 num_unlabeled = self.num_unlabeled,
                 prior = self.dataset_prior,
                 train=False,
                 device=self.device
            )


        if train_dataset in ['mnist', 'cifar']:
            self.tr_transform, self.te_transform = self.get_transforms()
            dataset_train.transform = self.tr_transform
            dataset_val.transform = self.tr_transform
            dataset_test.transform = self.te_transform


        train_dataloader = DataLoader(
            dataset_train,
            batch_size=self.train_batch_size,
            shuffle=True,
            drop_last=True,
        )

        val_dataloader = DataLoader(
        dataset_val,
        batch_size=self.test_batch_size,
        shuffle=False
        )

        test_dataloader = DataLoader(
             dataset_test,
             batch_size = self.test_batch_size,
             shuffle=False,
        )
    
        return train_dataloader, val_dataloader, test_dataloader


comp_rec_lst = [
    'comp.graphics','comp.os.ms-windows.misc', 'comp.sys.ibm.pc.hardware', 'comp.sys.mac.hardware', 'comp.windows.x',
    'rec.autos', 'rec.motorcycles', 'rec.sport.baseball', 'rec.sport.hockey'
    ]

comp_sci_lst = [
    'comp.graphics','comp.os.ms-windows.misc', 'comp.sys.ibm.pc.hardware', 'comp.sys.mac.hardware', 'comp.windows.x',
    'sci.crypt', 'sci.electronics', 'sci.med', 'sci.space'
    ]

comp_talk_lst = [
    'comp.graphics','comp.os.ms-windows.misc', 'comp.sys.ibm.pc.hardware', 'comp.sys.mac.hardware', 'comp.windows.x',
    'talk.politics.guns', 'talk.politics.mideast', 'talk.politics.misc','talk.religion.misc'
    ]

class BinaryBanana(Dataset):
    def __init__(
            self,
            pos_class: List = None,
            neg_class: List = None,
            num_labeled: int = None,
            num_unlabeled: int = None,
            prior: float = 0.5,
            train: bool = True,
    ):
        dataset = openml.datasets.get_dataset(1460)
        x, y, _, _ = dataset.get_data(target=dataset.default_target_attribute)
        x = x.to_numpy()
        y = LabelEncoder().fit_transform(y)
        self.data, self.targets = sample_dataset(x, y, train=train)
        self.data, self.targets = np.array(self.data), np.array(self.targets)
        self.data, self.y_true, self.y = binarize_dataset(
            features=self.data,
            targets=self.targets,
            pos_class=pos_class,
            neg_class=neg_class,
            num_labeled=num_labeled,
            num_unlabeled=num_unlabeled,
            prior=prior
        )
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y_true, y, idx


class BinarySusy(Dataset):
    def __init__(
            self,
            pos_class: List = None,
            neg_class: List = None,
            num_labeled: int = None,
            num_unlabeled: int = None,
            prior: float = 0.5,
            train: bool = True,
    ):
        
        sample_size = 50000
        lst = []

        # reservoir sampling
        with gzip.open("../data/SUSY.csv.gz", 'rt') as f:
            for i, line in enumerate(f):
                if i < sample_size:
                    lst.append(line)
                else:
                    j = random.randint(0, i)
                    if j < sample_size:
                        lst[j] = line
        data = np.loadtxt(StringIO("".join(lst)), delimiter=",")
        x, y = data[:, 1:], data[:, 0]
        self.data, self.targets = sample_dataset(x, y, train=train)
        self.data, self.y_true, self.y = binarize_dataset(
            features=self.data,
            targets=self.targets,
            pos_class=pos_class,
            neg_class=neg_class,
            num_labeled=num_labeled,
            num_unlabeled=num_unlabeled,
            prior=prior
        )
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y_true, y, idx


class BinaryIJCNN1(Dataset):
    def __init__(
            self,
            pos_class: List = None,
            neg_class: List = None,
            num_labeled: int = None,
            num_unlabeled: int = None,
            prior: float = 0.5,
            train: bool = True,
    ):
        x, y = fetch_libsvm("ijcnn1")
        self.data, self.targets = sample_dataset(x, y, train=train)
        self.data, self.targets = np.array(self.data), np.array(self.targets)
        self.data, self.y_true, self.y = binarize_dataset(
            features=self.data,
            targets=self.targets,
            pos_class=pos_class,
            neg_class=neg_class,
            num_labeled=num_labeled,
            num_unlabeled=num_unlabeled,
            prior=prior
        )
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y_true, y, idx


class BinaryA9A(Dataset):
    def __init__(
            self,
            pos_class: List = None,
            neg_class: List = None,
            num_labeled: int = None,
            num_unlabeled: int = None,
            prior: float = 0.5,
            train: bool = True,
    ):
        x, y = fetch_libsvm("a9a")
        x = x.toarray()
        self.data, self.targets = sample_dataset(x, y, train=train)
        self.data, self.targets = np.array(self.data), np.array(self.targets)
        self.data, self.y_true, self.y = binarize_dataset(
            features=self.data,
            targets=self.targets,
            pos_class=pos_class,
            neg_class=neg_class,
            num_labeled=num_labeled,
            num_unlabeled=num_unlabeled,
            prior=prior
        )
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y_true, y, idx

class BinaryCompRec(Dataset):
    def __init__(
            self,
            pos_class: List=None,
            neg_class: List=None,
            num_labeled: int=None,
            num_unlabeled: int=None,
            prior: float = 0.5,
            train: bool=True,
            device=None
    ):
        self.data, self.targets = text2vec(
            comp_rec_lst,
            batch_size=512,
            max_len=256,
            device=device)
        self.data, self.targets = sample_dataset(self.data, self.targets, train=train)
        self.data, self.targets = np.array(self.data), np.array(self.targets)
        self.data, self.y_true, self.y = binarize_dataset(
            features = self.data,
            targets = self.targets,
            pos_class=pos_class,
            neg_class=neg_class,
            num_labeled=num_labeled,
            num_unlabeled=num_unlabeled,
            prior=prior
        )

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y_true, y, idx
    
class BinaryCompSci(Dataset):
    def __init__(
            self,
            pos_class: List=None,
            neg_class: List=None,
            num_labeled: int=None,
            num_unlabeled: int=None,
            prior: float = 0.5,
            train: bool=True,
            device=None
    ):
        self.data, self.targets = text2vec(
            comp_sci_lst,
            batch_size=512,
            max_len=256,
            device=device)
        self.data, self.targets = sample_dataset(self.data, self.targets, train=train)
        self.data, self.targets = np.array(self.data), np.array(self.targets)
        self.data, self.y_true, self.y = binarize_dataset(
            features = self.data,
            targets = self.targets,
            pos_class=pos_class,
            neg_class=neg_class,
            num_labeled=num_labeled,
            num_unlabeled=num_unlabeled,
            prior=prior
        )

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y_true, y, idx

class BinaryCompTalk(Dataset):
    def __init__(
            self,
            pos_class: List=None,
            neg_class: List=None,
            num_labeled: int=None,
            num_unlabeled: int=None,
            prior: float = 0.5,
            train: bool=True,
            device = None
    ):
        self.data, self.targets = text2vec(
            comp_talk_lst,
            batch_size=512,
            max_len=256,
            device=device)
        self.data, self.targets = sample_dataset(self.data, self.targets, train=train)
        self.data, self.targets = np.array(self.data), np.array(self.targets)
        self.data, self.y_true, self.y = binarize_dataset(
            features = self.data,
            targets = self.targets,
            pos_class=pos_class,
            neg_class=neg_class,
            num_labeled=num_labeled,
            num_unlabeled=num_unlabeled,
            prior=prior
        )

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y_true, y, idx


class BinaryCIFAR10(datasets.CIFAR10):
    def __init__(self,
                 pos_class: List,
                 neg_class: List = None,
                 root=root_dir,
                 train: bool = True,
                 num_labeled: int = None,
                 num_unlabeled: int = None,
                 prior: float = 0.5):
        super().__init__(root=root, train=train, download=True)
        self.data, self.targets = np.array(self.data), np.array(self.targets)
        self.data, self.y_true, self.y = binarize_dataset(
            features=self.data,
            targets=self.targets,
            pos_class=pos_class,
            neg_class=neg_class,
            num_labeled=num_labeled,
            num_unlabeled=num_unlabeled,
            prior=prior
        )
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx): 
        img, y_true, y = self.data[idx], self.y_true[idx], self.y[idx]

        img = Image.fromarray(img.astype(np.uint8))
    
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        return img, y_true, y, idx  

    

class BinaryMNIST(datasets.MNIST):
    def __init__(
        self,
        pos_class: List,
        neg_class: List = None,
        root=root_dir,
        train: bool = True,
        num_labeled: int = None,
        num_unlabeled: int = None,
        prior: float = 0.5,
    ):
        super().__init__(root=root, train=train, download=True)
        self.data, self.targets = np.array(self.data), np.array(self.targets)
        self.multiclass_targets = self.targets
        self.data, self.y_true, self.y = binarize_dataset(
            features=self.data,
            targets=self.targets,
            pos_class=pos_class,
            neg_class=neg_class,
            num_labeled=num_labeled,
            num_unlabeled=num_unlabeled,
            prior=prior
        )

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx): 
        img, y_true, y = self.data[idx], self.y_true[idx], self.y[idx]

        img = Image.fromarray(img.astype(np.uint8))
    
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        return img, y_true, y, idx 


class BinarySVHN(Dataset):
    def __init__(
        self,
        pos_class: List,
        neg_class: List = None,
        root=root_dir,
        train: bool = True,
        num_labeled: int = None,
        num_unlabeled: int = None,
        prior: float = 0.5
    ):
        
        svhn_data = scipy.io.loadmat("../data/test_32x32.mat")
        self.data = svhn_data['X']
        self.data = np.transpose(self.data, (3,0,1,2))
        self.targets = svhn_data['y']
        self.targets[self.targets==10] = 0

        self.multiclass_targets = self.targets
        self.data, self.y_true, self.y = binarize_dataset(
            features=self.data,
            targets=self.targets,
            pos_class=pos_class,
            neg_class=neg_class,
            num_labeled=num_labeled,
            num_unlabeled=num_unlabeled,
            prior=prior
        )
        # self.data = self.data.transpose((0,3,1,2))
    def __len__(self):
         return len(self.data)
    
    def __getitem__(self, idx):
        img, y_true, y = self.data[idx], self.y_true[idx], self.y[idx]
        
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img.astype(np.uint8))

        if self.transform is not None:
            img = self.transform(img)

        return img, y_true, y, idx


class BinaryUSPS(datasets.USPS):
    def __init__(
        self,
        pos_class: List,
        neg_class: List = None,
        root=root_dir,
        train: bool = True,
        num_labeled: int = None,
        num_unlabeled: int = None,
        prior: float = 0.5
    ):
        super().__init__(root=root, train=train, download=True)
        self.data, self.targets = np.array(self.data), np.array(self.targets)
        self.multiclass_targets = self.targets
        self.data, self.y_true, self.y = binarize_dataset(
            features=self.data,
            targets=self.targets,
            pos_class=pos_class,
            neg_class=neg_class,
            num_labeled=num_labeled,
            num_unlabeled=num_unlabeled,
            prior=prior
        )
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx): 
        img, y_true, y = self.data[idx], self.y_true[idx], self.y[idx]

        img = Image.fromarray(img.astype(np.uint8))
    
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        return img, y_true, y, idx  



class BinaryCIFAR10v2(Dataset):
    def __init__(
        self,
        npz_file: str,
        pos_class: List,
        neg_class: List = None,
        root=root_dir,
        train: bool = True,
        num_labeled: int = None,
        num_unlabeled: int = None,
        prior: float = 0.5,
        transform = None

    ):
        data = np.load(npz_file)
        self.data = data["images"]
        self.targets = data["labels"]
        self.multiclass_targets = self.targets
        self.data, self.y_true, self.y = binarize_dataset(
            features = self.data,
            targets = self.targets,
            pos_class = pos_class,
            neg_class = neg_class,
            num_labeled = num_labeled,
            num_unlabeled = num_unlabeled,
            prior = prior
        )
      
    def __len__(self):
         return len(self.data)
    
    def __getitem__(self, idx):
        img = self.data[idx]
        y_true = self.y_true[idx]
        y = self.y[idx]

        img = Image.fromarray(img.astype(np.uint8))

        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        return img, y_true, y, idx
         


class BinaryCIFAR10C(Dataset):
    def __init__(
        self,
        pos_class: List,
        neg_class: List = None,
        root=root_dir,
        train: bool = True,
        num_labeled: int = None,
        num_unlabeled: int = None,
        prior: float = 0.5, 
        transform = None

    ):
        self.data, self.targets = self.load_cifar10c()
        
        self.data, self.y_true, self.y = binarize_dataset(
            features = self.data,
            targets = self.targets,
            pos_class = pos_class,
            neg_class = neg_class,
            num_labeled = num_labeled,
            num_unlabeled = num_unlabeled,
            prior = prior,
        )
        # self.data = self.data.transpose(0, 3, 1, 2)
    def load_cifar10c(self):
        file_list = [
            "brightness.npy", "contrast.npy", "defocus_blur.npy", "elastic_transform.npy",
            "fog.npy", "frost.npy", "gaussian_blur.npy", "gaussian_noise.npy", 
            "glass_blur.npy", "impulse_noise.npy", "jpeg_compression.npy",
            "motion_blur.npy", "pixelate.npy", "saturate.npy", "shot_noise.npy",
            "snow.npy", "spatter.npy", "speckle_noise.npy", "zoom_blur.npy"
        ]

        images = []
        labels = []
        labels_path = os.path.join(root_dir,"CIFAR-10-C/labels.npy")
        all_labels = np.load(labels_path)

        for file in file_list:
            file_path = os.path.join(root_dir, "CIFAR-10-C", file)
            img_data = np.load(file_path) 
            indices = np.random.choice(len(img_data), size=264, replace=False)

            sampled_images = img_data[indices]
            sampled_labels = all_labels[indices]

            images.append(sampled_images)
            labels.append(sampled_labels)
       
        images = np.concatenate(images, axis=0)
        labels = np.concatenate(labels, axis=0) 
        return images, labels

    def __len__(self):
         return len(self.data)
    

    def __getitem__(self, idx):
         img, y_true, y = self.data[idx], self.y_true[idx], self.y[idx]
        
         img = to_pil_image(img)
         if self.transform is not None:
             img = self.transform(img)
         return img, y_true, y, idx 



def binarize_dataset(
    features: np.ndarray,
    targets: np.ndarray,
    pos_class: List,
    neg_class: List=None,
    num_labeled: int=0,
    num_unlabeled: int=None,
    prior: float=None
):
    # Positive and Negative data indices
    p_data_idx = np.where(np.isin(targets, pos_class))[0]
    n_data_idx = np.where(np.isin(targets, neg_class) if neg_class else
                          np.isin(targets, pos_class, invert=True))[0]

    # Obtain labeled positive data 
    num_pos_labeled_per_cls = int(num_labeled / len(pos_class))
    p_ix = []
    for cls in pos_class:
        p_cls = np.where(np.isin(targets, cls))[0]
        p_ix.extend(np.random.choice(a=p_cls, size=num_pos_labeled_per_cls, replace=False))
    p_data = features[p_ix]
    p_labels = np.ones(len(p_data), dtype=targets.dtype)
    
    # Obtain unlabeled data
    if num_unlabeled and prior:
        n_pu = int(prior * num_unlabeled)
        n_nu = num_unlabeled - n_pu
        pu_ix = np.random.choice(a=p_data_idx, size=n_pu,
                                 replace=False if n_pu <= len(p_data_idx) else True)
        nu_ix = np.random.choice(a=n_data_idx, size=n_nu,
                                 replace=False if n_nu <= len(n_data_idx) else True)
        u_ix = np.concatenate((pu_ix, nu_ix), axis=0)
        u_data = features[u_ix]

        y_true = np.concatenate((np.ones(len(pu_ix), dtype=int), -np.ones(len(nu_ix), dtype=int)))
        y = np.zeros(len(u_data), dtype=int)
    else:
        remaining_p_ix = np.setdiff1d(p_data_idx, p_ix)
        u_ix = np.concatenate((remaining_p_ix, n_data_idx), axis=0)
        u_data = features[u_ix]

        y_true = np.concatenate((np.ones(len(remaining_p_ix), dtype=int), -np.ones(len(n_data_idx), dtype=int)))
        y = np.zeros(len(u_data), dtype=int)



    # Create final PU dataset
    features = np.concatenate((p_data, u_data), axis=0)
    y_true = np.concatenate((np.ones(len(p_data), dtype=int), y_true), axis=0)
    y = np.concatenate((p_labels, y), axis=0)

    # Shuffle and return
    features, y_true, y = shuffle(features, y_true, y, random_state=0)
    return features, y_true, y
    

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", use_fast=True)
bert = AutoModel.from_pretrained("distilbert-base-uncased")
#  batch_size=128, max_len=256,
@torch.no_grad()
def text2vec(groups, batch_size, max_len, device):
    texts, targets = fetch_20newsgroups(
        subset='all',
        categories=groups,
        remove=('headers', 'footers', 'quotes'),
        return_X_y=True
    )

    vec_lst = []
    bert.eval().to(device)

    for i in tqdm(range(0, len(texts), batch_size),desc='text embedding'):
        enc = tokenizer(
            texts[i:i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        cls_vec = bert(**enc).last_hidden_state[:, 0]   # (B,768)
        vec_lst.append(cls_vec.cpu())

    vecs = torch.cat(vec_lst, dim=0).numpy()        # (N,768)
    return vecs, np.array(targets)



# def text2vec(data_list):
#     data = fetch_20newsgroups(subset='all', categories=data_list, remove=('headers', 'footers', 'quotes'))
#     x, y = data.data, data.target

#     tfidf = TfidfVectorizer(max_features=5000)
#     x_tfidf = tfidf.fit_transform(x)
#     vec = TruncatedSVD(n_components=100).fit_transform(x_tfidf)
    
#     return vec, y

def sample_dataset(x, y, train=True):
    mean_vec = np.mean(x, axis=0)
    distances = np.linalg.norm(x - mean_vec, axis=1)
    c_med = np.median(distances)
    # print(f'distances: {distances}')
    # print(f'np.where(distances < c_med)[0]: {np.where(distances < c_med)[0]}')
    
    first_idx = np.where(distances < c_med)[0]
    second_idx = np.where(distances >= c_med)[0]

    np.random.shuffle(first_idx)
    np.random.shuffle(second_idx)

    split_train_1 = int(len(first_idx) * 0.1)
    split_train_2 = int(len(second_idx) * 0.9)

    split_test_1 = int(len(first_idx) * 0.9)
    split_test_2 = int(len(second_idx) * 0.1)
 
    train_1, train_2 = first_idx[:split_train_1], second_idx[:split_train_2]
    test_1, test_2 = first_idx[:split_test_1], second_idx[:split_test_2]

    train_indices = np.concatenate([train_1, train_2])
    test_indices = np.concatenate([test_1, test_2])

    x_tr, y_tr = x[train_indices], np.array(y)[train_indices]
    x_te, y_te = x[test_indices], np.array(y)[test_indices]


    if train:
        return x_tr, y_tr
    else:
        return x_te, y_te
    