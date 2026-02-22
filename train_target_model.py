import torch
import torchvision.datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F
from models import MNIST_target_net
import os

if __name__ == "__main__":
    use_cuda = True
    image_nc = 1
    batch_size = 256

    # Define device
    print("CUDA Available: ", torch.cuda.is_available())
    device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")

    # Prepare Dataset
    # [cite_start]หมายเหตุ: AdvGAN++ ใช้ Training set ในการเทรน Generator ดังนั้น Target Model ก็ควรเทรนมาอย่างดี [cite: 90]
    mnist_dataset = torchvision.datasets.MNIST('./dataset', train=True, transform=transforms.ToTensor(), download=True)
    train_dataloader = DataLoader(mnist_dataset, batch_size=batch_size, shuffle=True, num_workers=1)

    # Initialize Target Model
    target_model = MNIST_target_net().to(device)
    target_model.train()
    
    # Optimizer setup
    opt_model = torch.optim.Adam(target_model.parameters(), lr=0.001)
    epochs = 40

    print(f"Training Target Model for {epochs} epochs...")

    for epoch in range(epochs):
        loss_epoch = 0
        
        # Adjust learning rate at epoch 20
        if epoch == 20:
            for param_group in opt_model.param_groups:
                param_group['lr'] = 0.0001
        
        for i, data in enumerate(train_dataloader, 0):
            train_imgs, train_labels = data
            train_imgs, train_labels = train_imgs.to(device), train_labels.to(device)
            
            logits_model = target_model(train_imgs)
            loss_model = F.cross_entropy(logits_model, train_labels)
            
            # Important Fix: ใช้ .item() เพื่อไม่ให้สะสม Graph ใน Memory
            loss_epoch += loss_model.item() 

            opt_model.zero_grad()
            loss_model.backward()
            opt_model.step()

        # Print Average Loss per Epoch
        avg_loss = loss_epoch / len(train_dataloader)
        print('Epoch: %d | Loss: %.4f' % (epoch+1, avg_loss))

    # Save Model
    # [cite_start]โมเดลนี้จะถูกโหลดโดย AdvGANPlusPlus_Attack เพื่อใช้สกัด Feature (f) [cite: 38, 59]
    if not os.path.isdir('./models'):
        os.makedirs('./models') # สร้างโฟลเดอร์ถ้ายังไม่มี
        
    targeted_model_file_name = './MNIST_target_model.pth'
    torch.save(target_model.state_dict(), targeted_model_file_name)
    print(f"\nModel saved to: {targeted_model_file_name}")

    # ==========================================
    # Evaluation on Test Set
    # ==========================================
    target_model.eval()
    mnist_dataset_test = torchvision.datasets.MNIST('./dataset', train=False, transform=transforms.ToTensor(), download=True)
    test_dataloader = DataLoader(mnist_dataset_test, batch_size=batch_size, shuffle=False, num_workers=1)
    
    num_correct = 0
    total_samples = 0
    
    with torch.no_grad(): # ปิด Gradient calculation ตอน Test เพื่อความเร็ว
        for i, data in enumerate(test_dataloader, 0):
            test_img, test_label = data
            test_img, test_label = test_img.to(device), test_label.to(device)
            
            pred_lab = torch.argmax(target_model(test_img), 1)
            num_correct += torch.sum(pred_lab == test_label, 0)
            total_samples += test_img.size(0)

    accuracy = num_correct.item() / total_samples
    print('Target Model Accuracy on Test Set: %.4f (Should be > 0.98 for MNIST)' % (accuracy))