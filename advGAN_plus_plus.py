import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureExtractor(nn.Module):
    def __init__(self, model):
        super(FeatureExtractor, self).__init__()
        self.model = model
        self.features = None
        
        target_layer = None
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                target_layer = module
        
        if target_layer is None:
            raise ValueError("No Conv2d layer found in target model.")

        target_layer.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        self.features = output

    def forward(self, x):
        logits = self.model(x)
        return logits, self.features

class AdvGANPlusPlus_Attack:
    # [FIX] เพิ่ม image_size เข้ามาเป็น Parameter (Default=28 สำหรับ MNIST)
    def __init__(self, device, model, model_num_labels, image_nc, box_min, box_max, noise_dim=10, image_size=28):
        self.device = device
        self.model_num_labels = model_num_labels
        self.image_nc = image_nc
        self.box_min = box_min
        self.box_max = box_max
        self.noise_dim = noise_dim
        self.image_size = image_size

        # 1. Feature Extractor (f)
        self.target_model = FeatureExtractor(model).to(device)
        self.target_model.eval()
        
        # [FIX] ใช้ self.image_size แทนค่าคงที่ 28
        dummy_input = torch.zeros(1, image_nc, self.image_size, self.image_size).to(device)
        _, dummy_features = self.target_model(dummy_input)
        self.feature_flat_dim = dummy_features.view(1, -1).shape[1] 

        # 2. Generator (G)
        self.gen_input_dim = self.feature_flat_dim + noise_dim
        
        # นำเข้า Generator จาก models (ต้องแน่ใจว่า import มาแล้ว)
        from models import Generator, Discriminator 
        self.netG = Generator(self.gen_input_dim, image_nc).to(device)

        # 3. Discriminator (D)
        self.netDisc = Discriminator(image_nc).to(device)

        # [FIX] Paper-aligned LR: 0.01 -> 0.0002 for stable GAN training
        self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=0.0002, betas=(0.5, 0.999))
        self.optimizer_D = torch.optim.Adam(self.netDisc.parameters(), lr=0.0002, betas=(0.5, 0.999))

    def train_batch(self, x, labels):
        batch_size = x.size(0)

        # --- 1. Prepare Inputs ---
        with torch.no_grad():
            _, features = self.target_model(x)
        
        features_flat = features.view(batch_size, -1)
        noise = torch.randn(batch_size, self.noise_dim).to(self.device)
        gen_input = torch.cat((features_flat, noise), dim=1)

        # --- 2. Generate Adversary ---
        adv_images = self.netG(gen_input)
        adv_images = torch.clamp(adv_images, self.box_min, self.box_max)

        # --- 3. Train Discriminator ---
        self.optimizer_D.zero_grad()
        
        pred_real = self.netDisc(x)
        loss_D_real = F.mse_loss(pred_real, torch.ones_like(pred_real))
        
        pred_fake = self.netDisc(adv_images.detach())
        loss_D_fake = F.mse_loss(pred_fake, torch.zeros_like(pred_fake))
        
        loss_D = loss_D_real + loss_D_fake
        loss_D.backward()
        self.optimizer_D.step()

        # --- 4. Train Generator ---
        self.optimizer_G.zero_grad()
        pred_fake = self.netDisc(adv_images)
        loss_G_gan = F.mse_loss(pred_fake, torch.ones_like(pred_fake))

        # [FIX] Paper Eq: L_pert = E_x[||x - G(z|f(x))||_2^2]  (L2 squared norm, not MSE mean)
        loss_pert = torch.mean(torch.sum((adv_images - x).pow(2).view(batch_size, -1), dim=1))

        logits_adv, _ = self.target_model(adv_images)
        probs_adv = F.softmax(logits_adv, dim=1)
        
        true_probs = probs_adv.gather(1, labels.view(-1, 1))
        loss_adv = torch.mean(true_probs)

        alpha = 1.0 
        beta = 1.0 
        loss_G = loss_G_gan + (alpha * loss_adv) + (beta * loss_pert)

        loss_G.backward()
        self.optimizer_G.step()

        return loss_D.item(), loss_G_gan.item(), loss_pert.item(), loss_adv.item()

    def train(self, dataloader, epochs):
        self.netG.train()
        self.netDisc.train()
        
        for epoch in range(epochs):
            loss_d_sum = 0
            loss_g_sum = 0
            loss_pert_sum = 0
            loss_adv_sum = 0
            total_batches = 0
            
            for i, (data, labels) in enumerate(dataloader):
                data, labels = data.to(self.device), labels.to(self.device)
                l_d, l_g, l_p, l_a = self.train_batch(data, labels)
                
                loss_d_sum += l_d
                loss_g_sum += l_g
                loss_pert_sum += l_p
                loss_adv_sum += l_a
                total_batches += 1
            
            print(f"Epoch {epoch+1}/{epochs}: "
                  f"D_Loss={loss_d_sum/total_batches:.4f}, "
                  f"G_GAN={loss_g_sum/total_batches:.4f}, "
                  f"Pert={loss_pert_sum/total_batches:.4f}, "
                  f"Adv={loss_adv_sum/total_batches:.4f}")