import torch
import torchvision.datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import models
from models import MNIST_target_net

# ==========================================
# Configuration (Must match Training!)
# ==========================================
use_cuda = True
image_nc = 1
batch_size = 128
NOISE_DIM = 10  # **สำคัญ** ต้องตรงกับที่ใช้ตอน Train
BOX_MIN = 0
BOX_MAX = 1

# Define Device
print("CUDA Available: ", torch.cuda.is_available())
device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")

# ==========================================
# 1. Load Target Model & Setup Hooks
# ==========================================
pretrained_model = "./MNIST_target_model.pth"
target_model = MNIST_target_net().to(device)
target_model.load_state_dict(torch.load(pretrained_model))
target_model.eval()

# Hook เพื่อดึง Latent Features จาก Layer สุดท้าย (Conv4)
# ตาม Paper AdvGAN++ ที่ระบุว่าใช้ "last convolutional layer"
latent_features = {}

def get_activation(name):
    def hook(model, input, output):
        latent_features[name] = output
    return hook

# ลงทะเบียน Hook ที่ conv4 (Layer สุดท้ายก่อนเข้า FC)
target_model.conv4.register_forward_hook(get_activation('last_conv'))

# ==========================================
# 2. Determine Feature Dimensions
# ==========================================
# รัน Dummy input เพื่อดูขนาด Feature และคำนวณ input channel ของ Generator
dummy_input = torch.zeros(1, image_nc, 28, 28).to(device)
target_model(dummy_input)
dummy_feature = latent_features['last_conv']
feature_nc = dummy_feature.shape[1] 
print(f"Detected Feature Channels: {feature_nc}")
print(f"Feature Spatial Size: {dummy_feature.shape[2]}x{dummy_feature.shape[3]}")

# AdvGAN++ Generator Input = Feature Channels + Noise Dimension
gen_input_nc = feature_nc + NOISE_DIM 

# ==========================================
# 3. Load Generator (AdvGAN++)
# ==========================================
pretrained_generator_path = './models/netG_epoch_60.pth'
pretrained_G = models.Generator(gen_input_nc, image_nc).to(device)
pretrained_G.load_state_dict(torch.load(pretrained_generator_path))
pretrained_G.eval()

# ==========================================
# 4. Testing Function
# ==========================================
def test_advgan_plus_plus(dataloader, dataset_name):
    num_correct = 0
    total = 0
    
    print(f"Testing on {dataset_name}...")
    
    for i, data in enumerate(dataloader, 0):
        test_img, test_label = data
        test_img, test_label = test_img.to(device), test_label.to(device)
        curr_batch_size = test_img.size(0)

        # --- AdvGAN++ Inference Steps ---
        
        # Step 1: Extract Features f(x)
        # การเรียก target_model(test_img) จะไปกระตุ้น Hook ที่เราฝังไว้
        target_model(test_img)
        features = latent_features['last_conv'] # Shape: [Batch, feature_nc, H', W']
        
        # Step 2: Sample Noise z
        # ต้องสร้าง Noise ให้มี Spatial dimension (H', W') เท่ากับ Features
        noise = torch.randn(curr_batch_size, NOISE_DIM, features.size(2), features.size(3), device=device)
        
        # Step 3: Concatenate (Prior = f(x) + z)
        gen_input = torch.cat((features, noise), dim=1)
        
        # Step 4: Generate Perturbation
        perturbation = pretrained_G(gen_input)
        
        # Clipping & Adding to original image
        perturbation = torch.clamp(perturbation, -0.3, 0.3)
        adv_img = perturbation + test_img
        adv_img = torch.clamp(adv_img, BOX_MIN, BOX_MAX)
        
        # Step 5: Classify Adversarial Image
        pred_lab = torch.argmax(target_model(adv_img), 1)
        num_correct += torch.sum(pred_lab == test_label, 0)
        total += curr_batch_size

    acc = num_correct.item() / total
    print(f'{dataset_name} accuracy of adv imgs: {acc:.4f} ({num_correct.item()}/{total})\n')

# ==========================================
# 5. Run Tests
# ==========================================

# Test on MNIST Training Set
mnist_dataset_train = torchvision.datasets.MNIST('./dataset', train=True, transform=transforms.ToTensor(), download=True)
train_dataloader = DataLoader(mnist_dataset_train, batch_size=batch_size, shuffle=False, num_workers=1)
test_advgan_plus_plus(train_dataloader, "MNIST Training Dataset")

# Test on MNIST Testing Set
mnist_dataset_test = torchvision.datasets.MNIST('./dataset', train=False, transform=transforms.ToTensor(), download=True)
test_dataloader = DataLoader(mnist_dataset_test, batch_size=batch_size, shuffle=False, num_workers=1)
test_advgan_plus_plus(test_dataloader, "MNIST Testing Dataset")