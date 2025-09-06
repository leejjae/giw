import torch
import torch.nn as nn
import torch.nn.functional as F


class BananaNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, int(dim/2)) 
        self.fc2 = nn.Linear(int(dim/2), 1)

    def forward(self, x):
        x = self.fc1(x)
        x = F.sigmoid(x)
        x = self.fc2(x)
        return x
    

class VectorNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(dim, 10),
            nn.ReLU()
        )


        self.fc2 = nn.Linear(10, 1)
    

        # self.fc2 = nn.Sequential(
        #     nn.Linear(int(dim/2), int(dim/4)),
        #     nn.ReLU()
        # )

        # self.fc3 = nn.Linear(int(dim/4), 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        # x = self.fc3(x)
        return x
    


class MNISTNet(nn.Module):
    def __init__(self):
        super(MNISTNet, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2)
        )
        self.fc1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 120)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(120, 64),
            nn.ReLU()
        )
        self.fc3 = nn.Linear(64, 1)
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x) 
        x = self.fc3(x)
        return x



class CIFARNet(nn.Module):  
    def __init__(self):
        super(CIFARNet, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, padding=2), 
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)  
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 16x16 -> 8x8
        )

        self.fc1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 120)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(120, 64),
            nn.ReLU()
        )
        self.fc3 = nn.Sequential(
            nn.Linear(64, 1),
        )
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x


   