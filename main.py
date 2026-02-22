import torch
import torchvision.datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import os

# Import จากไฟล์ที่เราสร้างไว้
from advGAN_plus_plus import AdvGANPlusPlus_Attack 
from models import MNIST_target_net

def train_target_model(model, device, dataloader, epochs=5):
    """
    ฟังก์ชันแถม: สำหรับเทรน Target Model เบื้องต้น หากยังไม่มีไฟล์ .pth
    """
    print("Training Target Model (Pre-training)...")
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
        print(f"Target Model Epoch {epoch+1}/{epochs} Loss: {loss.item():.4f}")
    
    torch.save(model.state_dict(), "./MNIST_target_model.pth")
    print("Saved target model to ./MNIST_target_model.pth")

def main():
    use_cuda = True
    image_nc = 1
    epochs = 60
    batch_size = 128
    BOX_MIN = 0
    BOX_MAX = 1
    
    # Paper parameters
    NOISE_DIM = 10 

    print("CUDA Available: ", torch.cuda.is_available())
    device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")

    # 1. Dataset Setup
    # โหลด Dataset ก่อนเพื่อใช้เทรน Target Model ถ้าจำเป็น
    mnist_dataset = torchvision.datasets.MNIST('./dataset', train=True, transform=transforms.ToTensor(), download=True)
    dataloader = DataLoader(mnist_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    # 2. Load Target Model
    target_model_path = "./MNIST_target_model.pth"
    targeted_model = MNIST_target_net().to(device)
    
    if os.path.exists(target_model_path):
        targeted_model.load_state_dict(torch.load(target_model_path))
        print("Target model loaded successfully.")
    else:
        print("Target model not found. Training a new one...")
        train_target_model(targeted_model, device, dataloader)
        # โหลดใหม่อีกครั้งเพื่อให้แน่ใจ
        targeted_model.load_state_dict(torch.load(target_model_path))

    targeted_model.eval()
    model_num_labels = 10

    # 3. Initialize AdvGAN++ Attack
    # หมายเหตุ: เราไม่ต้องส่ง feature_nc เพราะ Class จะคำนวณ dimension ภายในเอง
    # เพื่อให้รองรับ Vector Concatenation ตาม Figure 1 [cite: 49]
    advGAN = AdvGANPlusPlus_Attack(device,
                                   targeted_model,
                                   model_num_labels,
                                   image_nc,
                                   BOX_MIN,
                                   BOX_MAX,
                                   noise_dim=NOISE_DIM)

    # 4. Train AdvGAN++
    print("Starting AdvGAN++ Training...")
    advGAN.train(dataloader, epochs)

if __name__ == '__main__':
    main()