import os
import json
import time
import math
import argparse
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.autograd import Variable
from torchvision.utils import save_image, make_grid

# --- IMPORTS ---
# ต้องมั่นใจว่าไฟล์ models.py, advGAN.py, advGAN_plus_plus.py อยู่โฟลเดอร์เดียวกัน
from models import CIFAR_target_net, MNIST_target_net
from advGAN_plus_plus import AdvGANPlusPlus_Attack
from advGAN import AdvGAN_Attack 

# ==========================================
# 1. Metric Helper Functions (PSNR & SSIM)
# ==========================================
def calculate_psnr(img1, img2):
    mse = F.mse_loss(img1, img2)
    if mse == 0: return 100.0
    max_pixel = 1.0
    return 20 * math.log10(max_pixel / math.sqrt(mse.item()))

def gaussian(window_size, sigma):
    gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)
    mu1_sq = mu1.pow(2); mu2_sq = mu2.pow(2); mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2
    C1 = 0.01**2; C2 = 0.03**2
    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean() if size_average else ssim_map.mean(1).mean(1).mean(1)

def calculate_ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(1)
    window = create_window(window_size, channel)
    if img1.is_cuda: window = window.cuda(img1.get_device())
    window = window.type_as(img1)
    return _ssim(img1, img2, window, window_size, channel, size_average)

# ==========================================
# 2. Experiment Manager Class
# ==========================================
class ExperimentManager:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if (torch.cuda.is_available() and config['use_cuda']) else "cpu")
        
        # --- Dataset Setup ---
        if self.config['dataset'] == 'MNIST':
            self.image_nc = 1
            self.image_size = 28
            self.classes = [str(i) for i in range(10)]
            self.model_filename = "target_model_mnist.pth"
        elif self.config['dataset'] == 'CIFAR10':
            self.image_nc = 3
            self.image_size = 32
            self.classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
            self.model_filename = "target_model_cifar.pth"
        else:
            raise ValueError("Dataset not supported. Choose 'MNIST' or 'CIFAR10'")

        # --- Model Filename Setup ---
        # แยกชื่อไฟล์ตามชนิดโมเดล (AdvGAN vs AdvGAN++) เพื่อไม่ให้เซฟทับกัน
        if self.config['model_type'] == 'AdvGAN++':
            self.gen_filename = f"generator_pp_{self.config['dataset'].lower()}.pth"
        else:
            self.gen_filename = f"generator_std_{self.config['dataset'].lower()}.pth"

        # Setup Directories
        self.exp_dir = os.path.join(config['output_dir'], config['exp_name'])
        self.models_dir = os.path.join(self.exp_dir, 'checkpoints')
        self.viz_dir = os.path.join(self.exp_dir, 'visualizations')
        
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.viz_dir, exist_ok=True)
        
        # Save Config
        with open(os.path.join(self.exp_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=4)
            
        print(f"=== Init: {config['model_type']} on {config['dataset']} ===")

    def get_dataloader(self, train=True):
        transform = transforms.Compose([transforms.ToTensor()])
        if self.config['dataset'] == 'MNIST':
            dataset = datasets.MNIST(root='./dataset', train=train, transform=transform, download=True)
        else:
            dataset = datasets.CIFAR10(root='./dataset', train=train, transform=transform, download=True)
        return DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=train, num_workers=2)

    def get_feature_extractor_hook(self, model):
        """Helper to capture latent features (Only used for AdvGAN++)"""
        features_storage = []
        def hook_fn(module, input, output):
            features_storage.clear()
            features_storage.append(output)
            
        target_layer = None
        for module in model.modules():
            if isinstance(module, torch.nn.Conv2d):
                target_layer = module
        if target_layer is None: raise ValueError("No Conv2d layer found")
            
        handle = target_layer.register_forward_hook(hook_fn)
        return handle, features_storage

    def run_target_training(self):
        print(f"\n[Step 1] Target Model ({self.config['dataset']})...")
        if self.config['dataset'] == 'MNIST':
            target_model = MNIST_target_net().to(self.device)
        else:
            target_model = CIFAR_target_net().to(self.device)
            
        target_path = os.path.join(self.models_dir, self.model_filename)
        
        if os.path.exists(target_path) and not self.config['force_retrain_target']:
            print(f"Loading existing target model: {target_path}")
            target_model.load_state_dict(torch.load(target_path))
        else:
            print(f"Training New Target Model...")
            target_model.train()
            optimizer = torch.optim.Adam(target_model.parameters(), lr=0.001)
            train_loader = self.get_dataloader(train=True)
            criterion = torch.nn.CrossEntropyLoss()
            
            for epoch in range(self.config['target_epochs']):
                total_loss = 0
                for images, labels in train_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    optimizer.zero_grad()
                    loss = criterion(target_model(images), labels)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                print(f"Target Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f}")
            torch.save(target_model.state_dict(), target_path)
            
        target_model.eval()
        return target_model

    def run_advgan_training(self, target_model):
        print(f"\n[Step 2] Training {self.config['model_type']}...")
        
        # --- SELECT ATTACK MODEL ---
        if self.config['model_type'] == 'AdvGAN++':
            attacker = AdvGANPlusPlus_Attack(
                device=self.device,
                model=target_model,
                model_num_labels=10,
                image_nc=self.image_nc,
                box_min=0,
                box_max=1,
                noise_dim=self.config['noise_dim'],
                image_size=self.image_size
            )
        else: # Standard AdvGAN
            attacker = AdvGAN_Attack(
                device=self.device,
                model=target_model,
                model_num_labels=10,
                image_nc=self.image_nc,
                box_min=0,
                box_max=1
            )
        
        gen_path = os.path.join(self.models_dir, self.gen_filename)

        if os.path.exists(gen_path) and not self.config['force_retrain_adv']:
            print(f"Loading Generator: {gen_path}")
            attacker.netG.load_state_dict(torch.load(gen_path, map_location=self.device))
        else:
            print("Start Training Generator...")
            dataloader = self.get_dataloader(train=True)
            attacker.train(dataloader, self.config['adv_epochs'])
            torch.save(attacker.netG.state_dict(), gen_path)
            print(f"Saved Generator to {gen_path}")
        
        # Return Generator and Feature Dim (Only needed for PP, else None)
        feat_dim = getattr(attacker, 'feature_flat_dim', None)
        return attacker.netG, feat_dim

    def generate_adversarial_batch(self, target_model, generator, images, feat_dim=None):
        """Helper to handle different inputs for different models"""
        if self.config['model_type'] == 'AdvGAN++':
            # AdvGAN++ needs Feature Extraction + Noise
            handle, feat_store = self.get_feature_extractor_hook(target_model)
            target_model(images) # Forward pass to get features
            features = feat_store[0].view(images.size(0), -1)
            handle.remove()
            
            noise = torch.randn(images.size(0), self.config['noise_dim']).to(self.device)
            gen_input = torch.cat((features, noise), dim=1)
            perturbation = generator(gen_input)
        else:
            # Standard AdvGAN takes Image as input
            perturbation = generator(images)
            
        perturbation = torch.clamp(perturbation, -0.3, 0.3)
        adv_images = torch.clamp(perturbation + images, 0, 1)
        return adv_images, perturbation

    def visualize_results(self, target_model, generator, feat_dim, num_images=10):
        print("\n[Step 3.1] Visualization...")
        target_model.eval(); generator.eval()
        
        loader = self.get_dataloader(train=False)
        images, labels = next(iter(loader))
        images, labels = images.to(self.device), labels.to(self.device)
        
        with torch.no_grad():
            adv_images, perturbation = self.generate_adversarial_batch(target_model, generator, images, feat_dim)
            outputs_adv = target_model(adv_images)
            _, preds_adv = torch.max(outputs_adv, 1)

        # Plotting Logic
        images_np = images.cpu().numpy()
        pert_np = perturbation.cpu().numpy()
        adv_np = adv_images.cpu().numpy()
        labels_np = labels.cpu().numpy()
        preds_np = preds_adv.cpu().numpy()
        
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        
        def save_plot(indices, suffix):
            if len(indices) == 0: return
            count = min(len(indices), num_images)
            idx_list = indices[:count]
            
            fig, axes = plt.subplots(3, count, figsize=(count*2, 6))
            if count == 1: axes = axes[:, None]
            
            for i, idx in enumerate(idx_list):
                img_show = np.transpose(images_np[idx], (1, 2, 0))
                pert_show = np.transpose(pert_np[idx], (1, 2, 0))
                adv_show = np.transpose(adv_np[idx], (1, 2, 0))
                
                cmap = 'gray' if self.image_nc == 1 else None
                if self.image_nc == 1:
                    img_show = img_show.squeeze(); pert_show = pert_show.squeeze(); adv_show = adv_show.squeeze()

                axes[0, i].imshow(img_show, cmap=cmap); axes[0, i].axis('off')
                axes[0, i].set_title(f"Org: {self.classes[labels_np[idx]]}", fontsize=9)
                
                # Normalize perturbation for display
                pert_vis = np.clip((pert_show * 5) + 0.5, 0, 1)
                axes[1, i].imshow(pert_vis, cmap=cmap); axes[1, i].axis('off')
                
                col = 'red' if preds_np[idx] != labels_np[idx] else 'green'
                axes[2, i].imshow(adv_show, cmap=cmap); axes[2, i].axis('off')
                axes[2, i].set_title(f"Adv: {self.classes[preds_np[idx]]}", color=col, fontsize=9)
                
            plt.tight_layout()
            path = os.path.join(self.viz_dir, f"{self.config['dataset']}_{self.config['model_type']}_{suffix}_{timestamp}.png")
            plt.savefig(path)
            plt.close()
            print(f"Saved Viz: {path}")

        save_plot(list(range(min(len(images), num_images))), "random")
        save_plot([i for i in range(len(labels)) if preds_np[i] != labels_np[i]], "fooled")

    def evaluate(self, target_model, generator, feat_dim):
        print(f"\n[Step 3.2] Evaluation ({self.config['model_type']} on {self.config['dataset']})...")
        loader = self.get_dataloader(train=False)
        target_model.eval(); generator.eval()
        
        total = 0; clean_corr = 0; adv_corr = 0
        l2_sum = 0; psnr_sum = 0; ssim_sum = 0
        
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                total += images.size(0)
                
                # Clean Acc
                clean_corr += (target_model(images).argmax(1) == labels).sum().item()
                
                # Adv Gen
                adv_images, _ = self.generate_adversarial_batch(target_model, generator, images, feat_dim)
                
                # Adv Acc
                adv_corr += (target_model(adv_images).argmax(1) == labels).sum().item()
                
                # Metrics
                l2_sum += torch.norm((adv_images - images).view(images.size(0), -1), p=2, dim=1).sum().item()
                psnr_sum += calculate_psnr(images, adv_images) * images.size(0)
                ssim_sum += calculate_ssim(images, adv_images).item() * images.size(0)

        # Summarize
        res = {
            "model": self.config['model_type'],
            "dataset": self.config['dataset'],
            "clean_acc": 100 * clean_corr / total,
            "adv_acc": 100 * adv_corr / total,
            "asr": 100 * (1 - adv_corr / total),
            "l2": l2_sum / total,
            "psnr": psnr_sum / total,
            "ssim": ssim_sum / total
        }
        
        print(f"\n--- RESULTS ({res['model']} on {res['dataset']}) ---")
        print(f"Clean Acc: {res['clean_acc']:.2f}%")
        print(f"Adv Acc:   {res['adv_acc']:.2f}%")
        print(f"ASR:       {res['asr']:.2f}%")
        print(f"L2: {res['l2']:.4f} | PSNR: {res['psnr']:.2f} | SSIM: {res['ssim']:.4f}")
        
        # Save
        ts = time.strftime("%Y%m%d-%H%M%S")
        with open(os.path.join(self.exp_dir, f"metrics_{res['dataset']}_{res['model']}_{ts}.json"), 'w') as f:
            json.dump(res, f, indent=4)

    def run(self):
        target_model = self.run_target_training()
        generator, feat_dim = self.run_advgan_training(target_model)
        
        if self.config['run_visualization']:
            self.visualize_results(target_model, generator, feat_dim)
        if self.config['run_evaluation']:
            self.evaluate(target_model, generator, feat_dim)
        print("\n=== Completed ===")

# ==========================================
# CONFIGURATION & EXECUTION
# ==========================================
if __name__ == "__main__":
    
    # 1. เลือก DATASET: 'MNIST' หรือ 'CIFAR10'
    SELECTED_DATASET = 'CIFAR10' 
    
    # 2. เลือก MODEL: 'AdvGAN' (Standard) หรือ 'AdvGAN++' (Enhanced)
    SELECTED_MODEL = 'AdvGAN' 

    config = {
        "dataset": SELECTED_DATASET,
        "model_type": SELECTED_MODEL,
        
        "exp_name": f"Exp_{SELECTED_MODEL}_{SELECTED_DATASET}",
        "output_dir": "./experiments",
        "use_cuda": True,
        
        "batch_size": 128,
        "noise_dim": 10,
        "target_epochs": 40, 
        "adv_epochs": 60,

        # Settings
        "force_retrain_target": False, 
        "force_retrain_adv": True, # เปลี่ยนเป็น True ถ้าอยากเทรน Generator ใหม่
        "run_visualization": True,
        "run_evaluation": True
    }
    
    manager = ExperimentManager(config)
    manager.run()