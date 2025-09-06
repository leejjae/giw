import os
import io
import gzip
import random
import scipy.io
from typing import Dict
from typing import List
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
import lightly.data as data
import torch.nn.functional as F
from PIL import Image, ImageOps, ImageFilter
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import DataLoader, Dataset, random_split 
from torchvision import datasets, transforms
from torchvision.transforms.functional import to_pil_image
from torchvision.transforms import functional as TF
from lightly.transforms import SimCLRTransform, SimCLRViewTransform
from lightly.transforms.multi_view_transform import MultiViewTransform

from sklearn.cluster import KMeans
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import LabelEncoder

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

root_dir = os.path.join(os.path.dirname(__file__), 'data/')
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
                 batch_size=512,
                 device=None):
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.train_batch_size = batch_size
        self.test_batch_size = batch_size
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
    class RandomFeatureDrop(object):
        def __init__(self, p=0.1, generator: torch.Generator | None = None):
            self.p = p
            self.g = generator or torch.Generator()
            if not self.g.initial_seed():
                self.g.manual_seed(torch.seed())  

        def __call__(self, x:torch.Tensor):
            rnd = torch.rand(x.shape, device=x.device, dtype=x.dtype, generator=self.g)
            mask = (rnd < self.p) & (x != 0)
            return x.masked_fill(mask, 0)
        
    class ValueJitter(object):
        def __init__(self, sigma=0.02, generator: torch.Generator | None = None):
            self.sigma = sigma
            self.g = generator or torch.Generator()
            if not self.g.initial_seed():
                self.g.manual_seed(torch.seed())  


        def __call__(self, x: torch.Tensor):
            noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=self.g)
            return x + self.sigma * noise

    class FieldWiseDrop(object):
        def __init__(self, field_slices: List[slice], p=0.2, generator: torch.Generator | None = None):
            self.slices, self.p = field_slices, p
            self.g = generator or torch.Generator()
            if not self.g.initial_seed():
                self.g.manual_seed(torch.seed())  


        def __call__(self, x: torch.Tensor):
            x = x.clone()
            for sl in self.slices:
                if torch.rand((), device=x.device, generator=self.g) < self.p:
                    x[..., sl] = 0      
            return x

    class GaussianBlur(object):
        def __init__(self, sigma):
            self.sigma = sigma
        
        def __call__(self, x):
            sigma  = random.uniform(self.sigma[0], self.sigma[1])
            x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
            return x
        
    class Solarization(object):
        def __init__(self, p):
            self.p = p

        def __call__(self, img):
            if random.random() < self.p:
                return ImageOps.solarize(img)
            else:
                return img
            
    class RandomRotate(object):
        def __init__(self, prob: float = 0.5, angle: int = 90):
            self.prob = prob
            self.angle = angle

        def __call__(self, sample):
            prob = np.random.random_sample()
            if prob < self.prob:
                sample = TF.rotate(sample, self.angle)
            return sample
   
    def get_transforms(self):

        ## TRAIN DATA
        if self.train_dataset == 'cifar': 
            # update dataset attributes
            mean, std = [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]
            model_ip_shape = 32

            mv_transform = SimCLRTransform(
                input_size = model_ip_shape,
                cj_strength=0.5,
                gaussian_blur=0.0
            )
            sv_transform = SimCLRViewTransform(
                input_size = model_ip_shape,
                cj_strength=0.5,
                gaussian_blur=0.0
            )
            basic_transform = transforms.Compose([
                 # transforms.ToPILImage(),
                 transforms.ToTensor(),
                 transforms.Normalize(mean=mean, std=std)
            ])

        elif self.train_dataset == 'mnist':
            mean, std = (0.5,), (0.5,)
            model_ip_shape = 28
            mnist_transform = transforms.Compose([
                # transforms.Grayscale(num_output_channels=3),
                transforms.RandomResizedCrop(model_ip_shape),
                transforms.RandomApply(
                    [transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                transforms.RandomApply([self.GaussianBlur([0.1, 2.0])], p=0.5),
				transforms.RandomHorizontalFlip(p=0.5),
				transforms.RandomPerspective(p=0.5),
				transforms.RandomVerticalFlip(p=0.5),
				self.RandomRotate(prob=0.5, angle=90),
				transforms.ToTensor(),
				transforms.Normalize(mean=mean, std=std)
            ])
            sv_transform = mnist_transform
            mv_transform = MultiViewTransform(transforms=[mnist_transform, mnist_transform])
            basic_transform = transforms.Compose([
                 transforms.ToTensor(),
                 transforms.Normalize(mean=mean, std=std)
            ])
        
        elif self.train_dataset in ['comp_rec','comp_sci','comp_talk',
                                    'banana','susy','ijcnn1','a9a']:
            
            base = torch.initial_seed() & 0x7FFFFFFF

            g1 = torch.Generator().manual_seed(base)
            g2 = torch.Generator().manual_seed(base + 1)

            # ── 멀티뷰 정의 ──────────────────────────────────────
            if self.train_dataset.startswith('comp_'):
                aug1 = self.RandomFeatureDrop(p=0.2, generator=g1)
                aug2 = self.RandomFeatureDrop(p=0.2, generator=g2)
            elif self.train_dataset in ['banana','susy','ijcnn1']:
                aug1 = self.ValueJitter(sigma=0.05, generator=g1)
                aug2 = self.ValueJitter(sigma=0.05, generator=g2)
            elif self.train_dataset == 'a9a':
                field_slices = [slice(0,3), slice(3,9), slice(9,15), ...]
                aug1 = self.FieldWiseDrop(field_slices, p=0.2, generator=g1)
                aug2 = self.FieldWiseDrop(field_slices, p=0.2, generator=g2)
            else:
                raise NotImplementedError


            mv_transform =  MultiViewTransform([aug1, aug2])
            sv_transform = aug1            
            basic_transform = lambda x: x       

        else:
            pass
        

        if self.test_dataset == 'usps': # origin: 1 x 16 x 16 ==> 1 x 28 x 28
            mean, std = (0.1703,), (0.3946,)
            model_ip_shape = 28
            basic_transform = transforms.Compose([
                 transforms.Resize(model_ip_shape),
                 transforms.ToTensor(),
                 transforms.Normalize(mean=mean, std=std)
            ])
            

        elif self.test_dataset == 'svhn': # origin: 3 x 32 x 32 ==> 1 x 28 x 28
            mean, std = (0.5,), (0.5,)
            model_ip_shape=28

            basic_transform = transforms.Compose([
                 transforms.Grayscale(num_output_channels=1),
                 transforms.Resize(model_ip_shape),
                 transforms.ToTensor(),
                 transforms.Normalize(mean=mean, std=std)
            ])
            

        elif self.test_dataset =='cifarv2':
            mean, std = [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]
            model_ip_shape = 32
            basic_transform = transforms.Compose([
                 transforms.ToTensor(),
                 transforms.Normalize(mean=mean, std=std)
            ])
            

        elif self.test_dataset =='cifar10c':
            mean, std = [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]
            model_ip_shape = 32
            basic_transform = transforms.Compose([
                 transforms.ToTensor(),
                 transforms.Normalize(mean=mean, std=std)
            ])
        else:
            pass

        return mv_transform, sv_transform, basic_transform
        


    def get_data(self):
        
        train_dataset = self.train_dataset
        test_dataset = self.test_dataset

        self.tr_pos_class = binary_class_mapping[train_dataset]['pos_classes']
        self.tr_neg_class = binary_class_mapping[train_dataset]['neg_classes']
        self.te_pos_class = binary_class_mapping[test_dataset]['pos_classes']
        self.te_neg_class = binary_class_mapping[test_dataset]['neg_classes']

        if train_dataset in ['mnist', 'cifar']:
            mv_train_dataset = self.dataset_map[train_dataset](
                pos_class = self.tr_pos_class,
                neg_class = self.tr_neg_class,
                num_labeled = self.num_labeled,
                num_unlabeled = self.num_unlabeled,
                prior = self.dataset_prior
            )
            sv_train_dataset = self.dataset_map[train_dataset](
                pos_class = self.tr_pos_class,
                neg_class = self.tr_neg_class,
                num_labeled = self.num_labeled,
                num_unlabeled = self.num_unlabeled,
                prior = self.dataset_prior
            )
            basic_dataset = self.dataset_map[train_dataset](
                pos_class = self.tr_pos_class,
                neg_class = self.tr_neg_class,
                num_labeled = self.num_labeled,
                num_unlabeled = self.num_unlabeled,
                prior = self.dataset_prior
            )
            
        else:
            mv_train_dataset = self.dataset_map[train_dataset](
                pos_class = self.tr_pos_class,
                neg_class = self.tr_neg_class,
                num_labeled = self.num_labeled,
                num_unlabeled = self.num_unlabeled,
                prior = self.dataset_prior,
                train=True,
                device=self.device
            )
            sv_train_dataset = self.dataset_map[train_dataset](
                pos_class = self.tr_pos_class,
                neg_class = self.tr_neg_class,
                num_labeled = self.num_labeled,
                num_unlabeled = self.num_unlabeled,
                prior = self.dataset_prior,
                train=True,
                device=self.device
            )
            basic_dataset = self.dataset_map[train_dataset](
                pos_class = self.tr_pos_class,
                neg_class = self.tr_neg_class,
                num_labeled = self.num_labeled,
                num_unlabeled = self.num_unlabeled,
                prior = self.dataset_prior,
                train=True,
                device=self.device
            )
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

        else:
            dataset_test = self.dataset_map[test_dataset](
                 pos_class = self.te_pos_class,
                 neg_class = self.te_neg_class,
                 num_labeled = 0,
                 num_unlabeled = self.num_unlabeled,
                 prior = self.dataset_prior,
                 train=False,
                 device=self.device
            )
            
        # define validation and test transform
        
        self.mv_transform, self.sv_transform, self.basic_transform = self.get_transforms()

        mv_train_dataset.transform = self.mv_transform
        sv_train_dataset.transform = self.basic_transform
        basic_dataset.transform = self.basic_transform
        dataset_test.transform = self.basic_transform

        mv_dataset = data.LightlyDataset.from_torch_dataset(mv_train_dataset)
        sv_dataset = data.LightlyDataset.from_torch_dataset(sv_train_dataset)
        train_dataset = data.LightlyDataset.from_torch_dataset(basic_dataset)
        test_dataset = data.LightlyDataset.from_torch_dataset(dataset_test)

        n_test_ds = len(test_dataset)
        n_obs = int(n_test_ds * 0.15)
        gen = torch.Generator().manual_seed(0)
        indices = torch.randperm(n_test_ds, generator=gen)[:n_obs]
        observed_subset = torch.utils.data.Subset(test_dataset, indices)




        train_mv_loader = DataLoader(
            mv_dataset,
            batch_size=self.train_batch_size,
            drop_last=True,
        )

        train_sv_loader = DataLoader(
            sv_dataset,
            batch_size=self.train_batch_size,
            drop_last=True
        )

        train_loader = DataLoader(
			train_dataset,
			batch_size=self.train_batch_size,
            drop_last=True
		)

        observed_test_loader = DataLoader(
            observed_subset,
            batch_size=self.test_batch_size,
            shuffle=True         
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.test_batch_size,
            shuffle=False
        )
        
        return train_mv_loader, train_sv_loader, train_loader, observed_test_loader, test_loader
    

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
            transform=None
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
        self.transform = transform
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        if self.transform is not None: 
           x = self.transform(x)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, (y_true, y)


class BinarySusy(Dataset):
    def __init__(
            self,
            pos_class: List = None,
            neg_class: List = None,
            num_labeled: int = None,
            num_unlabeled: int = None,
            prior: float = 0.5,
            train: bool = True,
            transform = None
    ):
          
        sample_size = 50000
        lst = []

        # reservoir sampling
        with gzip.open("data/SUSY.csv.gz", 'rt') as f:
            for i, line in enumerate(f):
                if i < sample_size:
                    lst.append(line)
                else:
                    j = random.randint(0, i)
                    if j < sample_size:
                        lst[j] = line
        data = np.loadtxt(io.StringIO("".join(lst)), delimiter=",")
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
        self.transform = transform
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        if self.transform is not None: 
           x = self.transform(x)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, (y_true, y)


class BinaryIJCNN1(Dataset):
    def __init__(
            self,
            pos_class: List = None,
            neg_class: List = None,
            num_labeled: int = None,
            num_unlabeled: int = None,
            prior: float = 0.5,
            train: bool = True,
            transform = None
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
        self.transform = transform
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        if self.transform is not None: 
           x = self.transform(x)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, (y_true, y)


class BinaryA9A(Dataset):
    def __init__(
            self,
            pos_class: List = None,
            neg_class: List = None,
            num_labeled: int = None,
            num_unlabeled: int = None,
            prior: float = 0.5,
            train: bool = True,
            transform = None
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
        self.transform = transform
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        if self.transform is not None: 
           x = self.transform(x)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, (y_true, y)

class BinaryCompRec(Dataset):
    def __init__(
            self,
            pos_class: List=None,
            neg_class: List=None,
            num_labeled: int=None,
            num_unlabeled: int=None,
            prior: float = 0.5,
            train: bool=True,
            transform = None,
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
        self.transform = transform
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        if self.transform is not None: 
           x = self.transform(x)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, (y_true, y)
    
class BinaryCompSci(Dataset):
    def __init__(
            self,
            pos_class: List=None,
            neg_class: List=None,
            num_labeled: int=None,
            num_unlabeled: int=None,
            prior: float = 0.5,
            train: bool=True,
            transform = None,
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
        self.transform = transform

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        if self.transform is not None: 
           x = self.transform(x)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, (y_true, y)

class BinaryCompTalk(Dataset):
    def __init__(
            self,
            pos_class: List=None,
            neg_class: List=None,
            num_labeled: int=None,
            num_unlabeled: int=None,
            prior: float = 0.5,
            train: bool=True,
            transform = None,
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
        self.transform = transform

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        if self.transform is not None: 
           x = self.transform(x)
        y_true = torch.tensor(self.y_true[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, (y_true, y)


class BinaryCIFAR10(datasets.CIFAR10):

    def __init__(self,
                 pos_class: List,
                 neg_class: List = None,
                 root=root_dir,
                 train: bool = True,
                 num_labeled: int = None,
                 num_unlabeled: int = None,
                 prior: float = 0.5,
                 mixup_alpha: float = None,
                 num_mixup : int = None):
        super().__init__(root=root, train=train, download=True)
        self.data, self.targets = np.array(self.data), np.array(self.targets)
        self.multiclass_target = self.targets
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

        return img, (y_true, y) 

    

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
        mixup_alpha: float = None,
        num_mixup : int = None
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
        # self.data = torch.from_numpy(self.data)

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx): 
        img, y_true, y = self.data[idx], self.y_true[idx], self.y[idx]

        img = Image.fromarray(img.astype(np.uint8))
    
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        return img, (y_true, y)  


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
        
        svhn_data = scipy.io.loadmat("data/test_32x32.mat")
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

        return img, (y_true, y) 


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

        return img, (y_true, y)   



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
        # self.data = torch.tensor(self.data, dtype=torch.float32).permute(0, 3, 1, 2)
        # self.targets = torch.tensor(self.targets, dtype=torch.long)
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

        return img, (y_true, y) 
         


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
            file_path = os.path.join("data/CIFAR-10-C", file)
            img_data = np.load(file_path) 
            indices = np.random.choice(len(img_data), size=550, replace=False)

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
         return img, (y_true, y) 


class PseudoLabeledData(Dataset):
    def __init__(self, dataloader, enc: nn.Module, transform=None, img=True):
        self.dataset = dataloader.dataset.dataset
        self.data = []
        self.pseudo_labels = []
        self.transform = transform

        features, labels = [], []
        with ((torch.no_grad())):
            for x, _, y in dataloader:
                x, y = x.to(enc.device), y.to(enc.device)
                if img:
                    feature = enc(x, train=False).squeeze()
                else:
                    feature = enc(x).squeeze()
                feature = F.normalize(feature, dim=1)
                features.extend(feature.cpu().numpy())
                labels.extend(y.cpu().numpy())
        
        features = np.array(features)
        labels = np.array(labels)

        clustering = KMeans(n_cluster=2, init='k-means++', random_state=0, n_init='auto')
        cluster_assignments = clustering.fit_predict(features)

        p_ix = np.where(labels == 1)[0]
        p_samples = features[p_ix]
        centroid_p = np.mean(p_samples, axis=0)

        cluster_centers = clustering.cluster_centers_
        distances = np.linalg.norm(cluster_centers - centroid_p, axis=1)
        pos_cluster_ix = np.argmin(distances)

        pseudo_labels = np.zeros_like(cluster_assignments)
        pseudo_labels[cluster_assignments == pos_cluster_ix] = 1

        self.data = dataloader.dataset.dataset.data
        self.pseudo_labels = pseudo_labels

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        data_sample = self.dataset[idx]
        img,_ = data_sample
        pseudo_label = self.pseudo_labels[idx]
        return img, pseudo_label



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
    

def vector_augment(x, sigma=0.05, p_drop=0.1):
    noise_view = x + torch.randn_like(x) * sigma

    drop_mask = (torch.rand_like(x) > p_drop).float()
    dropout_view = x * drop_mask
    return noise_view, dropout_view
    