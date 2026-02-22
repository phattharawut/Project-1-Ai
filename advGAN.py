import torch.nn as nn
import torch
import numpy as np
import torch.nn.functional as F
import torchvision
import os
import models # Import models.py

models_path = './experiments/checkpoints/' # ปรับ Path ให้ตรงกัน

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

class AdvGAN_Attack:
    def __init__(self, device, model, model_num_labels, image_nc, box_min, box_max):
        output_nc = image_nc
        self.device = device
        self.model_num_labels = model_num_labels
        self.model = model
        self.input_nc = image_nc
        self.output_nc = output_nc
        self.box_min = box_min
        self.box_max = box_max
        self.gen_input_nc = image_nc
        
        # [CHANGE] ใช้ AdvGAN_Generator (Image-to-Image)
        self.netG = models.AdvGAN_Generator(self.gen_input_nc, image_nc).to(device)
        self.netDisc = models.Discriminator(image_nc).to(device)

        self.netG.apply(weights_init)
        self.netDisc.apply(weights_init)

        self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=0.001)
        self.optimizer_D = torch.optim.Adam(self.netDisc.parameters(), lr=0.001)

        if not os.path.exists(models_path):
            os.makedirs(models_path, exist_ok=True)

    def train_batch(self, x, labels):
        # optimize D
        for i in range(1):
            perturbation = self.netG(x)
            
            # Clipping
            adv_images = torch.clamp(perturbation, -0.3, 0.3) + x
            adv_images = torch.clamp(adv_images, self.box_min, self.box_max)

            self.optimizer_D.zero_grad()
            pred_real = self.netDisc(x)
            loss_D_real = F.mse_loss(pred_real, torch.ones_like(pred_real))
            loss_D_real.backward()

            pred_fake = self.netDisc(adv_images.detach())
            loss_D_fake = F.mse_loss(pred_fake, torch.zeros_like(pred_fake))
            loss_D_fake.backward()
            loss_D_GAN = loss_D_fake + loss_D_real
            self.optimizer_D.step()

        # optimize G
        for i in range(1):
            self.optimizer_G.zero_grad()
            
            pred_fake = self.netDisc(adv_images)
            loss_G_fake = F.mse_loss(pred_fake, torch.ones_like(pred_fake))
            loss_G_fake.backward(retain_graph=True)

            loss_perturb = torch.mean(torch.norm(perturbation.view(perturbation.shape[0], -1), 2, dim=1))

            logits_model = self.model(adv_images)
            probs_model = F.softmax(logits_model, dim=1)
            onehot_labels = torch.eye(self.model_num_labels, device=self.device)[labels]

            real = torch.sum(onehot_labels * probs_model, dim=1)
            other, _ = torch.max((1 - onehot_labels) * probs_model - onehot_labels * 10000, dim=1)
            zeros = torch.zeros_like(other)
            loss_adv = torch.max(real - other, zeros)
            loss_adv = torch.sum(loss_adv)

            adv_lambda = 10
            pert_lambda = 1
            loss_G = adv_lambda * loss_adv + pert_lambda * loss_perturb
            loss_G.backward()
            self.optimizer_G.step()

        return loss_D_GAN.item(), loss_G_fake.item(), loss_perturb.item(), loss_adv.item()

    def train(self, train_dataloader, epochs):
        print("Start Training Standard AdvGAN...")
        self.netG.train()
        self.netDisc.train()
        
        for epoch in range(1, epochs+1):
            # Dynamic LR adjustment (simplified)
            if epoch == 50:
                for param_group in self.optimizer_G.param_groups: param_group['lr'] = 0.0001
                for param_group in self.optimizer_D.param_groups: param_group['lr'] = 0.0001
            if epoch == 80:
                for param_group in self.optimizer_G.param_groups: param_group['lr'] = 0.00001
                for param_group in self.optimizer_D.param_groups: param_group['lr'] = 0.00001

            loss_D_sum = 0
            loss_G_fake_sum = 0
            loss_perturb_sum = 0
            loss_adv_sum = 0
            
            for i, (images, labels) in enumerate(train_dataloader):
                images, labels = images.to(self.device), labels.to(self.device)
                
                l_d, l_g, l_p, l_a = self.train_batch(images, labels)
                
                loss_D_sum += l_d
                loss_G_fake_sum += l_g
                loss_perturb_sum += l_p
                loss_adv_sum += l_a

            num_batch = len(train_dataloader)
            print("Epoch %d: D: %.3f, G_fake: %.3f, Pert: %.3f, Adv: %.3f" %
                  (epoch, loss_D_sum/num_batch, loss_G_fake_sum/num_batch,
                   loss_perturb_sum/num_batch, loss_adv_sum/num_batch))

            if epoch % 20 == 0:
                torch.save(self.netG.state_dict(), os.path.join(models_path, f'advGAN_netG_epoch_{epoch}.pth'))