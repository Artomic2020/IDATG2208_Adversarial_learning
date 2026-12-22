from torch import nn

class SmallCNN(nn.Module):  #PyTorch base class nn.Module
    # 5 layer CNN for 32 x 32 RGB images
    
    def __init__(self, num_classes):
        super().__init__()  #calls the initializer of the parent class, nn.Module
        
        #nn.Sequential runs layers in order
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=False), # takes 3 RGB chanels and produces 8 feature maps
            nn.BatchNorm2d(8), # handles image feature maps shaped [batch, channels(8), height, width]
            nn.ReLU(),       
        )
        #first convolution outputs [batch, 8, 32, 32]
        
        #block 2 convolusion takes the 8 feature maps from Block 1 and produces 16
        self.block2 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1, bias=False), 
            nn.BatchNorm2d(16), 
            nn.ReLU(), 
            #The max pool then takes the largest value in each 2×2 patch, shrinking each map from 32×32 to 16×16
            nn.MaxPool2d(kernel_size=2, stride=2) #
        )
        #Block 2 outputs [batch, 16, 16, 16]
        
        #Block 3  convolusion takes the 16 feature maps from Block 2 and produces 32  (no pooling)
        self.block3 = nn.Sequential(
            nn.Conv2d(16,32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32), 
            nn.ReLU(),
        )
        #Block 3 output shape is [batch, 32, 16, 16]
        
        #Block 4  convolusion takes the 32 feature maps from Block 3 and produces 64  (with pooling)
        self.block4 = nn.Sequential(
            nn.Conv2d(32,64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64), 
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) #each map shrinks from 16×16 to 8×8
        )
        #Block 4 outputs [batch, 64, 8, 8].
        
        
        #Block 5  convolusion takes the 64 feature maps from Block 4 and produces 128
        self.block5 = nn.Sequential(
            nn.Conv2d(64,128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128), 
            nn.ReLU(),
        )
        #Block 5 outputs [batch, 128, 8, 8].
         
            
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        #averages the 64 values in each 8×8 feature map into one value per map
        self.fc = nn.Linear(128, num_classes) #(self.fc can turn them into 100 class scores for CIFAR‑100 or 10 for SVHN.)
        
        
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.fc(x)
        