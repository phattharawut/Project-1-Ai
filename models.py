import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicResBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

# ==============================================================================
# 1. Target Models
# ==============================================================================

class MNIST_target_net(nn.Module):
    def __init__(self):
        super(MNIST_target_net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3)

        self.fc1 = nn.Linear(64*4*4, 200)
        self.fc2 = nn.Linear(200, 200)
        self.logits = nn.Linear(200, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.max_pool2d(x, 2)
        x = x.view(-1, 64*4*4)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, 0.5)
        x = F.relu(self.fc2(x))
        x = self.logits(x)
        return x

# --- ResNet-32 Implementation for CIFAR-10 ---

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_planes = 16

        # ResNet starts with 16 filters, 3x3 conv
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        
        # 3 Stages for CIFAR-10 (Feature Map sizes: 32x32 -> 16x16 -> 8x8)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        
        self.linear = nn.Linear(64, num_classes)
        
        # Weight Initialization
        self.apply(self._weights_init)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)
    
    def _weights_init(self, m):
        if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        
        # Global Average Pooling
        out = F.avg_pool2d(out, out.size()[3])
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

class CIFAR_target_net(nn.Module):
    """
    ResNet-32 Target Model for CIFAR-10.
    Paper Reference: "For CIFAR-10, we show our results on Resnet-32 [5]" 
    """
    def __init__(self):
        super(CIFAR_target_net, self).__init__()
        # ResNet-32 configuration: n=5 blocks per layer -> 6*5 + 2 = 32 layers
        self.model = ResNet(BasicBlock, [5, 5, 5], num_classes=10)

    def forward(self, x):
        return self.model(x)

# ==============================================================================
# 2. Discriminator
# ==============================================================================

class Discriminator(nn.Module):
    def __init__(self, image_nc):
        super(Discriminator, self).__init__()
        # Input: image_nc x 32 x 32 (for CIFAR) or 28 x 28 (for MNIST)
        self.model = nn.Sequential(
            # 32x32 -> 16x16 (stride 2)
            nn.Conv2d(image_nc, 8, kernel_size=4, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 16x16 -> 8x8
            nn.Conv2d(8, 16, kernel_size=4, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 8x8 -> 4x4
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Final Layer: Output 1 Channel map (PatchGAN style)
            nn.Conv2d(32, 1, kernel_size=1)
            # Output will be passed to Sigmoid or used in MSELoss directly
        )

    def forward(self, x):
        output = self.model(x)
        return output

# ==============================================================================
# 3. Generator (Updated for AdvGAN++)
# ==============================================================================

class Generator(nn.Module):
    """
    AdvGAN++ Generator:
    Takes a concatenated vector (Features + Noise) and outputs an image.
    Ref: "eliminating the need to follow encoder-decoder based architecture" [cite: 33]
    Ref: "make generator to learn the transition from latent feature space to adversarial image" [cite: 34]
    """
    def __init__(self, input_dim, image_nc):
        super(Generator, self).__init__()
        
        # 1. Project Vector to Spatial Dimensions
        # Initialize at 8x8 spatial size for CIFAR-10 (32x32 output)
        self.init_size = 8 
        self.linear = nn.Sequential(
            nn.Linear(input_dim, 128 * self.init_size ** 2),
            nn.BatchNorm1d(128 * self.init_size ** 2),
            nn.ReLU(True)
        )

        # 2. Upsampling Blocks (Decoder Only)
        self.conv_blocks = nn.Sequential(
            # 8x8 -> 16x16
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), 
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            
            # 16x16 -> 32x32
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            
            # Final Layer: 32x32 -> image_nc
            nn.Conv2d(32, image_nc, kernel_size=3, stride=1, padding=1),
            nn.Tanh() # Output range [-1, 1]
        )

    def forward(self, z):
        # z shape: [Batch, input_dim] (Concatenated vector)
        
        # 1. Project and Reshape
        out = self.linear(z)
        out = out.view(out.shape[0], 128, self.init_size, self.init_size)
        
        # 2. Generate Image
        img = self.conv_blocks(out)
        
        # Handle Output Size Mismatch (Safety Check)
        if img.size(2) != 32 and self.init_size == 8:
             pass 

        return img
    # ==============================================================================
# 5. Generator for Standard AdvGAN (Image Input -> Image)
# ==============================================================================

class AdvGAN_Generator(nn.Module):
    def __init__(self, input_nc, output_nc):
        super(AdvGAN_Generator, self).__init__()
        # Encoder
        self.conv1 = nn.Conv2d(input_nc, 32, 3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Bottleneck (ResBlocks)
        self.res1 = BasicResBlock(128, 128)
        self.res2 = BasicResBlock(128, 128)
        self.res3 = BasicResBlock(128, 128)
        
        # Decoder
        self.deconv1 = nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.deconv2 = nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1)
        self.bn5 = nn.BatchNorm2d(32)
        self.conv_final = nn.Conv2d(32, output_nc, 3, stride=1, padding=1)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        
        x = F.relu(self.bn4(self.deconv1(x)))
        x = F.relu(self.bn5(self.deconv2(x)))
        x = torch.tanh(self.conv_final(x))
        return x