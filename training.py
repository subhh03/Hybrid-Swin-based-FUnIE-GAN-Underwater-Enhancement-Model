import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2
from torch.cuda.amp import autocast, GradScaler
from google.colab import drive
import time
import gc

# Mount Google Drive
drive.mount('/content/drive')

# Verify GPU availability
print(f"GPU available: {torch.cuda.is_available()}")
print(f"GPU name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

# Define Improved Swin Transformer-based Feature Extractor
class SwinFeatureExtractor(nn.Module):
    def __init__(self, embed_dim=64, window_size=8):
        super().__init__()
        self.window_size = window_size
        self.embed_dim = embed_dim

        # Initial embedding
        self.conv1 = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1)
        self.norm1 = nn.LayerNorm(embed_dim)

        # Multiple attention blocks for better feature extraction
        self.attn1 = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8)
        self.attn2 = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8)

        # Edge-aware convolution
        self.edge_aware = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1)
        )

        self.norm2 = nn.LayerNorm(embed_dim)
        self.final_conv = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        B, C, H, W = x.shape

        # Residual connection
        residual = x

        # First attention block
        x = self.conv1(x)
        x_flat = x.flatten(2).transpose(1, 2)  # Shape: [B, H*W, embed_dim]
        x_flat = self.norm1(x_flat)
        x_attn1, _ = self.attn1(x_flat, x_flat, x_flat)

        # Second attention block
        x_attn2, _ = self.attn2(x_attn1, x_attn1, x_attn1)
        x = x_attn2.transpose(1, 2).reshape(B, self.embed_dim, H, W)

        # Edge-aware processing
        edge_features = self.edge_aware(x)

        # Combine with residual
        x = x + edge_features + residual

        # Final processing
        x_flat = x.flatten(2).transpose(1, 2)
        x_flat = self.norm2(x_flat)
        x = x_flat.transpose(1, 2).reshape(B, self.embed_dim, H, W)
        x = self.final_conv(x)

        return x

# Improved Hybrid Generator
class HybridGenerator(nn.Module):
    def __init__(self, embed_dim=64):
        super().__init__()
        # Initial feature extraction
        self.initial_conv = nn.Conv2d(3, embed_dim, kernel_size=3, stride=1, padding=1)

        # Swin feature extractor
        self.swin_feat_extractor = SwinFeatureExtractor(embed_dim=embed_dim)

        # Decoder with skip connection
        self.upconv1 = nn.Sequential(
            nn.Conv2d(embed_dim, 48, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm2d(48),  # Instance norm works better for image generation
            nn.ReLU()
        )

        self.upconv2 = nn.Sequential(
            nn.Conv2d(48, 32, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm2d(32),
            nn.ReLU()
        )

        # Edge-preserving final layer
        self.final_conv = nn.Sequential(
            nn.Conv2d(32 + embed_dim, 3, kernel_size=3, stride=1, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        initial_features = self.initial_conv(x)
        swin_features = self.swin_feat_extractor(initial_features)

        # Skip connection from input features
        x = self.upconv1(swin_features)
        x = self.upconv2(x)

        # Concatenate with original features for better detail preservation
        x = torch.cat([x, initial_features], dim=1)
        x = self.final_conv(x)

        return x

# Discriminator with spectral normalization for improved stability
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1)),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

# Enhanced Loss Functions with Edge Preservation
class HybridLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
        # Reduced reliance on L2 loss which causes blurriness
        self.l2_loss = nn.MSELoss()

        # VGG for perceptual loss
        self.vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:9].eval()
        for param in self.vgg.parameters():
            param.requires_grad = False

        # ImageNet normalization
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Sobel filters for edge detection
        self.register_buffer('sobel_x', torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                                   dtype=torch.float32).view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer('sobel_y', torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                                   dtype=torch.float32).view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    def perceptual_loss(self, x, y):
        # Normalize inputs for VGG
        x_norm = (x + 1) / 2  # Convert from [-1,1] to [0,1]
        y_norm = (y + 1) / 2
        x_norm = (x_norm - self.mean) / self.std
        y_norm = (y_norm - self.mean) / self.std
        return self.l1_loss(self.vgg(x_norm), self.vgg(y_norm))

    def edge_loss(self, x, y):
        # Extract edges
        x_edges_x = F.conv2d(x, self.sobel_x, padding=1, groups=3)
        x_edges_y = F.conv2d(x, self.sobel_y, padding=1, groups=3)
        x_edges = torch.sqrt(x_edges_x**2 + x_edges_y**2 + 1e-8)

        y_edges_x = F.conv2d(y, self.sobel_x, padding=1, groups=3)
        y_edges_y = F.conv2d(y, self.sobel_y, padding=1, groups=3)
        y_edges = torch.sqrt(y_edges_x**2 + y_edges_y**2 + 1e-8)

        # L1 loss on edges promotes sharpness
        return self.l1_loss(x_edges, y_edges)

    def forward(self, real, fake, disc_real, disc_fake):
        # Adversarial loss
        adv_loss = self.mse_loss(disc_fake, torch.ones_like(disc_fake)) * 0.1

        # Perceptual loss
        perc_loss = self.perceptual_loss(real, fake)

        # Pixel-wise loss - use primarily L1 which preserves edges better
        pixel_loss = self.l1_loss(real, fake) + 0.5 * self.l2_loss(real, fake)

        # Edge preservation loss
        sharp_loss = self.edge_loss(real, fake)

        # Total loss with tuned weights
        return adv_loss + 5 * perc_loss + 2 * pixel_loss + 8 * sharp_loss

# Custom Dataset
class UnderwaterDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = [f for f in os.listdir(root_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = os.path.join(self.root_dir, self.image_files[idx])
        image = Image.open(img_name).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image

# Helper function to save sample images
def save_sample_images(input_tensor, output_tensor, epoch, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    # Denormalize and convert to numpy arrays
    input_np = ((input_tensor.numpy().transpose(1, 2, 0) + 1) / 2 * 255).astype(np.uint8)
    output_np = ((output_tensor.numpy().transpose(1, 2, 0) + 1) / 2 * 255).astype(np.uint8)

    # Convert to PIL images and save
    Image.fromarray(input_np).save(f"{save_dir}/input_epoch_{epoch+1}.png")
    Image.fromarray(output_np).save(f"{save_dir}/output_epoch_{epoch+1}.png")

# Training Pipeline with Improved Stability and Mixed Precision
class HybridFUnIEGAN:
    def __init__(self, lr=0.0001, batch_size=8, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.generator = HybridGenerator().to(device)
        self.discriminator = Discriminator().to(device)
        self.loss = HybridLoss().to(device)
        self.optim_G = torch.optim.Adam(self.generator.parameters(), lr=lr, betas=(0.5, 0.999))
        self.optim_D = torch.optim.Adam(self.discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
        self.batch_size = batch_size
        self.scheduler_G = torch.optim.lr_scheduler.CosineAnnealingLR(self.optim_G, T_max=50, eta_min=lr/10)
        self.scheduler_D = torch.optim.lr_scheduler.CosineAnnealingLR(self.optim_D, T_max=50, eta_min=lr/10)

        # Initialize mixed precision scaler
        self.scaler_G = GradScaler()
        self.scaler_D = GradScaler()

    def train_step(self, real):
        real = real.to(self.device)

        # Train discriminator with mixed precision
        self.optim_D.zero_grad()

        with autocast():
            # Generate fake images
            fake = self.generator(real)

            # Discriminate real and fake images
            disc_real = self.discriminator(real)
            disc_fake = self.discriminator(fake.detach())

            # Calculate discriminator loss
            loss_D = (torch.mean((disc_real - 1) ** 2) + torch.mean(disc_fake ** 2)) * 0.5

        # Scale loss and backpropagate
        self.scaler_D.scale(loss_D).backward()
        self.scaler_D.step(self.optim_D)
        self.scaler_D.update()

        # Train generator with mixed precision
        self.optim_G.zero_grad()

        with autocast():
            # Get updated discriminator output for fake images
            disc_fake = self.discriminator(fake)

            # Calculate generator loss
            loss_G = self.loss(real, fake, disc_real, disc_fake)

        # Scale loss and backpropagate
        self.scaler_G.scale(loss_G).backward()

        # Apply gradient clipping
        self.scaler_G.unscale_(self.optim_G)
        torch.nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=1.0)

        self.scaler_G.step(self.optim_G)
        self.scaler_G.update()

        # Monitor GPU memory usage
        if torch.cuda.is_available():
            gpu_memory_allocated = torch.cuda.memory_allocated(0) / 1e9
            gpu_memory_reserved = torch.cuda.memory_reserved(0) / 1e9
        else:
            gpu_memory_allocated = 0
            gpu_memory_reserved = 0

        return loss_D.item(), loss_G.item(), fake.detach(), gpu_memory_allocated, gpu_memory_reserved

    def save_checkpoint(self, epoch, path='/content/drive/MyDrive/underwater_model_checkpoints'):
        os.makedirs(path, exist_ok=True)
        torch.save({
            'epoch': epoch,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_G_state_dict': self.optim_G.state_dict(),
            'optimizer_D_state_dict': self.optim_D.state_dict(),
            'scheduler_G_state_dict': self.scheduler_G.state_dict(),
            'scheduler_D_state_dict': self.scheduler_D.state_dict(),
            'scaler_G_state_dict': self.scaler_G.state_dict(),
            'scaler_D_state_dict': self.scaler_D.state_dict(),
        }, f"{path}/checkpoint_epoch_{epoch}.pth")

    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.optim_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
        self.optim_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
        self.scheduler_G.load_state_dict(checkpoint['scheduler_G_state_dict'])
        self.scheduler_D.load_state_dict(checkpoint['scheduler_D_state_dict'])
        if 'scaler_G_state_dict' in checkpoint and 'scaler_D_state_dict' in checkpoint:
            self.scaler_G.load_state_dict(checkpoint['scaler_G_state_dict'])
            self.scaler_D.load_state_dict(checkpoint['scaler_D_state_dict'])
        return checkpoint['epoch']

    def enhance_image(self, image_tensor):
        """
        Enhance a single image tensor using the trained generator with additional sharpness enhancement
        """
        self.generator.eval()
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            if image_tensor.dim() == 3:  # Add batch dimension if needed
                image_tensor = image_tensor.unsqueeze(0)

            # Generate enhanced image
            enhanced = self.generator(image_tensor)

            # Additional sharpness enhancement
            # Convert to numpy for easier processing
            enhanced_np = enhanced.cpu().squeeze(0).permute(1, 2, 0).numpy()
            enhanced_np = (enhanced_np + 1) / 2  # Convert from [-1,1] to [0,1]

            # Apply unsharp mask for additional sharpening
            kernel_size = 5
            sigma = 1.0
            amount = 1.5
            threshold = 0

            # Apply unsharp mask using OpenCV
            blurred = cv2.GaussianBlur(enhanced_np, (kernel_size, kernel_size), sigma)
            sharpened = enhanced_np + amount * (enhanced_np - blurred)
            sharpened = np.clip(sharpened, 0, 1)

            # Convert back to tensor
            sharpened_tensor = torch.from_numpy(sharpened).permute(2, 0, 1).unsqueeze(0).to(self.device)
            sharpened_tensor = sharpened_tensor * 2 - 1  # Convert back to [-1,1]

            return sharpened_tensor

    def visualize_results(self, input_image, enhanced_image):
        """
        Visualize the input and enhanced images side by side
        """
        # Convert tensors to numpy arrays
        input_np = input_image.cpu().numpy().transpose(1, 2, 0)
        enhanced_np = enhanced_image.cpu().numpy().transpose(1, 2, 0)

        # Denormalize from [-1, 1] to [0, 1]
        input_np = (input_np + 1) / 2
        enhanced_np = (enhanced_np + 1) / 2

        # Clip values to [0, 1]
        input_np = np.clip(input_np, 0, 1)
        enhanced_np = np.clip(enhanced_np, 0, 1)

        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        # Plot images
        axes[0].imshow(input_np)
        axes[0].set_title('Input Image')
        axes[0].axis('off')

        axes[1].imshow(enhanced_np)
        axes[1].set_title('Enhanced Image')
        axes[1].axis('off')

        plt.tight_layout()
        plt.show()

# Example Usage
def main():
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Create directories in Google Drive
    results_dir = '/content/drive/MyDrive/underwater_results'
    checkpoints_dir = '/content/drive/MyDrive/underwater_model_checkpoints'
    best_model_dir = '/content/drive/MyDrive/underwater_model_checkpoints/best'

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)

    # Create model with better hyperparameters
    model = HybridFUnIEGAN(lr=0.0001, batch_size=4)  # Smaller batch size for Colab

    # Set up data transformations
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(),  # Data augmentation
        transforms.RandomRotation(10),      # Data augmentation
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalize to [-1, 1]
    ])

    # Set up dataset - update this path to your Google Drive location
    dataset_path = "/content/drive/MyDrive/raw-890"  # Update this path

    # Resume training from checkpoint if available
    start_epoch = 0
    latest_checkpoint = None

    if os.path.exists(checkpoints_dir):
        checkpoint_files = [f for f in os.listdir(checkpoints_dir) if f.startswith('checkpoint_epoch_')]
        if checkpoint_files:
            latest_checkpoint = max(checkpoint_files, key=lambda x: int(x.split('_')[-1].split('.')[0]))
            latest_checkpoint = os.path.join(checkpoints_dir, latest_checkpoint)
            print(f"Found checkpoint: {latest_checkpoint}")
            start_epoch = model.load_checkpoint(latest_checkpoint)
            print(f"Resuming training from epoch {start_epoch}")

    # Check if dataset exists
    if os.path.exists(dataset_path):
        dataset = UnderwaterDataset(dataset_path, transform=transform)
        print(f"Dataset loaded with {len(dataset)} images")

        # Create data loader with proper worker count
        num_workers = 2  # Reduce for Colab to avoid memory issues
        train_loader = DataLoader(
            dataset,
            batch_size=model.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,  # Faster data transfer to GPU
            drop_last=True    # Avoid issues with small batches
        )

        # Training loop with early stopping
        num_epochs = 150
        best_loss = float('inf')
        patience = 10
        patience_counter = 0

        # Training loop
        for epoch in range(start_epoch, num_epochs):
            epoch_loss_D = 0.0
            epoch_loss_G = 0.0
            model.generator.train()
            model.discriminator.train()
            start_time = time.time()

            for i, images in enumerate(train_loader):
                loss_D, loss_G, fake_images, gpu_allocated, gpu_reserved = model.train_step(images)
                epoch_loss_D += loss_D
                epoch_loss_G += loss_G

                if i % 5 == 0:  # Print every 5 batches
                    print(f"Epoch {epoch+1}/{num_epochs}, Batch {i}/{len(train_loader)}: Loss D: {loss_D:.4f}, Loss G: {loss_G:.4f}")
                    print(f"GPU Memory: Allocated {gpu_allocated:.2f} GB, Reserved {gpu_reserved:.2f} GB")

                # Save sample outputs more frequently
                if i == 0 and epoch % 2 == 0:
                    # Save sample
                    sample_input = images[0].cpu()
                    sample_output = fake_images[0].cpu()

                    # Save images
                    save_sample_images(sample_input, sample_output, epoch, results_dir)

                # Explicitly clear unnecessary tensors
                if i % 10 == 0:
                    torch.cuda.empty_cache()

            # Calculate average loss
            avg_loss_D = epoch_loss_D / len(train_loader)
            avg_loss_G = epoch_loss_G / len(train_loader)
            epoch_time = time.time() - start_time
            print(f"Epoch {epoch+1}/{num_epochs} - Avg Loss D: {avg_loss_D:.4f}, Avg Loss G: {avg_loss_G:.4f}, Time: {epoch_time:.2f}s")

            # Early stopping based on generator loss
            if avg_loss_G < best_loss:
                best_loss = avg_loss_G
                patience_counter = 0
                # Save best model
                model.save_checkpoint(epoch + 1, path=best_model_dir)
                print(f"New best model saved (Loss G: {avg_loss_G:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

            # Update learning rate
            model.scheduler_D.step()
            model.scheduler_G.step()

            # Save model checkpoint every 5 epochs
            if (epoch + 1) % 5 == 0:
                model.save_checkpoint(epoch + 1)
                print(f"Checkpoint saved at epoch {epoch+1}")

            # Explicitly clear cache at the end of each epoch
            torch.cuda.empty_cache()
            gc.collect()

        print("Training completed!")

        # Load the best model for evaluation
        print("Loading best model for evaluation...")
        best_model_path = os.path.join(best_model_dir, f"checkpoint_epoch_{epoch + 1 - patience_counter}.pth")
        if os.path.exists(best_model_path):
            model.load_checkpoint(best_model_path)
        else:
            print(f"Best model not found at {best_model_path}, using last checkpoint")
    else:
        print(f"Dataset directory {dataset_path} not found. Please provide a valid dataset path.")
        return

    # Test the model on sample images
    print("\nTesting model on sample images...")
    try:
        if os.path.exists(dataset_path):
            # Create a test loader with a few images
            test_loader = DataLoader(dataset, batch_size=4, shuffle=True)
            test_images = next(iter(test_loader))

            # Process each test image
            for i in range(min(4, len(test_images))):
                # Get single image
                test_image = test_images[i].unsqueeze(0)

                # Enhance the image with the improved method
                enhanced_image = model.enhance_image(test_image)

                # Visualize and save results
                test_image_squeezed = test_image.squeeze(0)
                enhanced_image_squeezed = enhanced_image.squeeze(0)

                # Save the results
                test_input_np = ((test_image_squeezed.cpu().numpy().transpose(1, 2, 0) + 1) / 2 * 255).astype(np.uint8)
                enhanced_output_np = ((enhanced_image_squeezed.cpu().numpy().transpose(1, 2, 0) + 1) / 2 * 255).astype(np.uint8)

                Image.fromarray(test_input_np).save(f"{results_dir}/final_input_{i}.png")
                Image.fromarray(enhanced_output_np).save(f"{results_dir}/final_enhanced_{i}.png")

                # Also visualize the results
                model.visualize_results(test_image_squeezed, enhanced_image_squeezed)

            print("Test completed. Results saved in Google Drive.")

    except Exception as e:
        print(f"Error during testing: {e}")

if __name__ == "__main__":
    main()