# Underwater Image Enhancement Testing Script
# This script loads a pre-trained HybridFUnIEGAN model and uses it to enhance underwater images
# and evaluate using multiple metrics

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights
from torch.utils.data import DataLoader
from torchvision import transforms
import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2
from google.colab import drive, files
import time
import gc
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

# Mount Google Drive
drive.mount('/content/drive')

# Check GPU availability
print(f"GPU available: {torch.cuda.is_available()}")
print(f"GPU name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

# Define Swin Feature Extractor (same as in training code)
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

# Hybrid Generator (same as in training code)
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
            nn.InstanceNorm2d(48),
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

# Discriminator (for completeness, not used in testing)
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

# Hybrid Loss (will be instantiated but not used in testing)
class HybridLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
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

    def forward(self, real, fake, disc_real, disc_fake):
        # This won't be used in testing, but needed for model loading
        return self.mse_loss(fake, real)

# Metrics calculation class
class ImageQualityMetrics:
    @staticmethod
    def calculate_mse(img1, img2):
        """Calculate Mean Squared Error between two images"""
        return np.mean((img1 - img2) ** 2)

    @staticmethod
    def calculate_rmse(img1, img2):
        """Calculate Root Mean Squared Error between two images"""
        return np.sqrt(np.mean((img1 - img2) ** 2))

    @staticmethod
    def calculate_psnr(img1, img2):
        """Calculate Peak Signal-to-Noise Ratio"""
        # Convert to float to avoid overflow
        img1 = img1.astype(np.float32)
        img2 = img2.astype(np.float32)

        # Calculate PSNR using skimage
        return psnr(img1, img2, data_range=255)

    @staticmethod
    def calculate_ssim(img1, img2):
        """Calculate Structural Similarity Index"""
        # Convert to grayscale for SSIM
        if img1.shape[-1] == 3:  # If RGB
            img1_gray = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
            img2_gray = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
        else:
            img1_gray = img1
            img2_gray = img2

        return ssim(img1_gray, img2_gray, data_range=255)

    @staticmethod
    def calculate_color_accuracy(img1, img2):
        """Calculate color accuracy as color histogram similarity"""
        # Calculate color histograms
        hist1 = cv2.calcHist([img1], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        hist2 = cv2.calcHist([img2], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])

        # Normalize histograms
        cv2.normalize(hist1, hist1, 0, 1.0, cv2.NORM_MINMAX)
        cv2.normalize(hist2, hist2, 0, 1.0, cv2.NORM_MINMAX)

        # Compare histograms using correlation method
        return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

    @staticmethod
    def calculate_edge_preservation(img1, img2):
        """Calculate edge preservation quality"""
        # Convert to grayscale
        if img1.shape[-1] == 3:  # If RGB
            img1_gray = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
            img2_gray = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
        else:
            img1_gray = img1
            img2_gray = img2

        # Detect edges
        edges1 = cv2.Canny(img1_gray, 100, 200)
        edges2 = cv2.Canny(img2_gray, 100, 200)

        # Calculate similarity between edge maps
        return ssim(edges1, edges2, data_range=255)

    @staticmethod
    def calculate_noise_ratio(img):
        """Calculate noise ratio based on variance in high-frequency components"""
        # Convert to grayscale
        if img.shape[-1] == 3:  # If RGB
            img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            img_gray = img

        # Apply high-pass filter
        kernel = np.array([[-1, -1, -1],
                           [-1,  8, -1],
                           [-1, -1, -1]])
        high_freq = cv2.filter2D(img_gray, -1, kernel)

        # Calculate variance in high-frequency components
        return np.var(high_freq) / np.mean(img_gray)

    @staticmethod
    def evaluate_image_pair(input_img, enhanced_img, reference_img=None):
        """
        Evaluate image pair with multiple metrics
        If reference_img is None, enhanced_img is compared with input_img
        """
        if reference_img is None:
            reference_img = input_img

        metrics = {}

        # Basic metrics
        metrics['mse'] = ImageQualityMetrics.calculate_mse(enhanced_img, reference_img)
        metrics['rmse'] = ImageQualityMetrics.calculate_rmse(enhanced_img, reference_img)
        metrics['psnr'] = ImageQualityMetrics.calculate_psnr(enhanced_img, reference_img)
        metrics['ssim'] = ImageQualityMetrics.calculate_ssim(enhanced_img, reference_img)

        # Advanced metrics
        metrics['color_accuracy'] = ImageQualityMetrics.calculate_color_accuracy(enhanced_img, reference_img)
        metrics['edge_preservation'] = ImageQualityMetrics.calculate_edge_preservation(enhanced_img, reference_img)

        # Noise metrics
        metrics['input_noise_ratio'] = ImageQualityMetrics.calculate_noise_ratio(input_img)
        metrics['enhanced_noise_ratio'] = ImageQualityMetrics.calculate_noise_ratio(enhanced_img)
        metrics['noise_reduction'] = metrics['input_noise_ratio'] / max(metrics['enhanced_noise_ratio'], 1e-10)

        return metrics

# Primary Testing Class
class UnderwaterImageEnhancementTester:
    def __init__(self, checkpoint_path, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.generator = HybridGenerator().to(device)
        self.discriminator = Discriminator().to(device)

        # Load the model from checkpoint
        self.load_model(checkpoint_path)

        # Set up the transformation for input images
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalize to [-1, 1]
        ])

        # Initialize metrics calculator
        self.metrics = ImageQualityMetrics()

    def load_model(self, checkpoint_path):
        """Load the model weights from a checkpoint"""
        print(f"Loading model from {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.generator.load_state_dict(checkpoint['generator_state_dict'])
            self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    def enhance_image(self, image_tensor):
        """Enhance a single image tensor using the trained generator"""
        self.generator.eval()
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            if image_tensor.dim() == 3:  # Add batch dimension if needed
                image_tensor = image_tensor.unsqueeze(0)

            # Generate enhanced image
            enhanced = self.generator(image_tensor)

            # Apply additional sharpness enhancement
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

    def process_image_file(self, img_path, save_dir=None):
        """Process a single image file and return enhanced version"""
        try:
            # Load and transform the image
            img = Image.open(img_path).convert('RGB')
            input_tensor = self.transform(img)

            # Enhance the image
            enhanced_tensor = self.enhance_image(input_tensor)

            # Convert tensors to numpy for visualization
            input_np = ((input_tensor.numpy().transpose(1, 2, 0) + 1) / 2 * 255).astype(np.uint8)
            enhanced_np = ((enhanced_tensor.cpu().squeeze(0).permute(1, 2, 0).numpy() + 1) / 2 * 255).astype(np.uint8)

            # Calculate image quality metrics
            metrics_results = self.metrics.evaluate_image_pair(input_np, enhanced_np)

            # Save if requested
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                file_name = os.path.basename(img_path)
                input_save_path = os.path.join(save_dir, f"input_{file_name}")
                output_save_path = os.path.join(save_dir, f"enhanced_{file_name}")

                Image.fromarray(input_np).save(input_save_path)
                Image.fromarray(enhanced_np).save(output_save_path)

                # Save metrics to a text file
                metrics_path = os.path.join(save_dir, f"metrics_{os.path.splitext(file_name)[0]}.txt")
                with open(metrics_path, 'w') as f:
                    for metric, value in metrics_results.items():
                        f.write(f"{metric}: {value}\n")

                print(f"Saved enhanced image to {output_save_path}")
                print(f"Saved metrics to {metrics_path}")

            return input_np, enhanced_np, metrics_results
        except Exception as e:
            print(f"Error processing image {img_path}: {e}")
            return None, None, None

    def visualize_comparison(self, input_np, enhanced_np, metrics=None, title="Underwater Image Enhancement"):
        """Visualize the input and enhanced images side by side with metrics"""
        if input_np is None or enhanced_np is None:
            print("Cannot visualize: Input or enhanced image is None")
            return

        # Create figure for comparison
        plt.figure(figsize=(14, 8))

        # Show input image
        plt.subplot(1, 2, 1)
        plt.imshow(input_np)
        plt.title("Original Image")
        plt.axis('off')

        # Show enhanced image
        plt.subplot(1, 2, 2)
        plt.imshow(enhanced_np)
        plt.title("Enhanced Image")
        plt.axis('off')

        plt.suptitle(title)

        # Add metrics as text if available
        if metrics:
            metrics_text = "\n".join([
                f"PSNR: {metrics['psnr']:.2f}dB",
                f"SSIM: {metrics['ssim']:.4f}",
                f"MSE: {metrics['mse']:.2f}",
                f"RMSE: {metrics['rmse']:.2f}",
                f"Color Accuracy: {metrics['color_accuracy']:.4f}",
                f"Edge Preservation: {metrics['edge_preservation']:.4f}",
                f"Noise Reduction: {metrics['noise_reduction']:.2f}x"
            ])
            plt.figtext(0.02, 0.02, metrics_text, fontsize=9,
                        bbox=dict(facecolor='white', alpha=0.8))

        plt.tight_layout()
        plt.show()

    def batch_process_directory(self, input_dir, output_dir, max_images=10):
        """Process all images in a directory and save results"""
        image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        if not image_files:
            print(f"No image files found in {input_dir}")
            return

        # Limit the number of images to process
        if max_images > 0 and len(image_files) > max_images:
            image_files = image_files[:max_images]

        print(f"Processing {len(image_files)} images from {input_dir}")

        # Create a summary metrics file
        summary_file = os.path.join(output_dir, 'metrics_summary.csv')
        os.makedirs(output_dir, exist_ok=True)

        with open(summary_file, 'w') as f:
            # Write header
            f.write("Image,MSE,RMSE,PSNR,SSIM,Color_Accuracy,Edge_Preservation,Input_Noise,Enhanced_Noise,Noise_Reduction\n")

        all_metrics = []

        for i, img_file in enumerate(image_files):
            print(f"Processing image {i+1}/{len(image_files)}: {img_file}")
            img_path = os.path.join(input_dir, img_file)
            input_np, enhanced_np, metrics = self.process_image_file(img_path, output_dir)

            if metrics:
                all_metrics.append(metrics)

                # Append to summary file
                with open(summary_file, 'a') as f:
                    f.write(f"{img_file},{metrics['mse']:.4f},{metrics['rmse']:.4f}," +
                           f"{metrics['psnr']:.4f},{metrics['ssim']:.4f}," +
                           f"{metrics['color_accuracy']:.4f},{metrics['edge_preservation']:.4f}," +
                           f"{metrics['input_noise_ratio']:.4f},{metrics['enhanced_noise_ratio']:.4f}," +
                           f"{metrics['noise_reduction']:.4f}\n")

            # Visualize every few images
            if (i % 2 == 0) and input_np is not None:
                self.visualize_comparison(input_np, enhanced_np, metrics, title=f"Enhancement: {img_file}")

        # Calculate and display average metrics
        if all_metrics:
            avg_metrics = {metric: np.mean([m[metric] for m in all_metrics]) for metric in all_metrics[0].keys()}

            print("\nAverage Metrics Across All Images:")
            print(f"MSE: {avg_metrics['mse']:.4f}")
            print(f"RMSE: {avg_metrics['rmse']:.4f}")
            print(f"PSNR: {avg_metrics['psnr']:.4f} dB")
            print(f"SSIM: {avg_metrics['ssim']:.4f}")
            print(f"Color Accuracy: {avg_metrics['color_accuracy']:.4f}")
            print(f"Edge Preservation: {avg_metrics['edge_preservation']:.4f}")
            print(f"Average Noise Reduction: {avg_metrics['noise_reduction']:.4f}x")

            # Save average metrics
            with open(os.path.join(output_dir, 'average_metrics.txt'), 'w') as f:
                for metric, value in avg_metrics.items():
                    f.write(f"{metric}: {value}\n")

        print(f"Finished processing {len(image_files)} images. Results saved to {output_dir}")
        print(f"Metrics summary saved to {summary_file}")

# Main function for running the image enhancement testing
def main():
    # Configuration
    checkpoint_path = '/content/drive/MyDrive/underwater_model_checkpoints/best/checkpoint_epoch_XX.pth'  # Update with your checkpoint file
    output_dir = '/content/drive/MyDrive/underwater_enhanced_results'

    # Ask user for model checkpoint
    print("Please specify the path to your model checkpoint:")
    print("Example: /content/drive/MyDrive/underwater_model_checkpoints/best/checkpoint_epoch_10.pth")
    user_checkpoint = input("Enter checkpoint path (or press Enter to use default): ")
    if user_checkpoint:
        checkpoint_path = user_checkpoint

    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found at {checkpoint_path}")
        checkpoint_dir = os.path.dirname(checkpoint_path)
        if os.path.exists(checkpoint_dir):
            files = [f for f in os.listdir(checkpoint_dir) if f.startswith('checkpoint_epoch_')]
            if files:
                print("Available checkpoints:")
                for file in files:
                    print(f" - {os.path.join(checkpoint_dir, file)}")
                user_choice = input("Select one of these checkpoints: ")
                if os.path.exists(user_choice):
                    checkpoint_path = user_choice
                else:
                    print("Invalid checkpoint path. Exiting.")
                    return
            else:
                print(f"No checkpoints found in {checkpoint_dir}. Exiting.")
                return
        else:
            print(f"Checkpoint directory {checkpoint_dir} not found. Exiting.")
            return

    # Initialize the tester
    tester = UnderwaterImageEnhancementTester(checkpoint_path)

    # Process directory mode (removed options 1 and 3)
    print("\nProcessing images from a directory")
    input_dir = input("Enter the path to your input directory: ")

    if not os.path.exists(input_dir):
        print(f"Directory {input_dir} not found. Exiting.")
        return

    max_images = int(input("Enter maximum number of images to process (0 for all): "))

    # Process the directory
    tester.batch_process_directory(input_dir, output_dir, max_images)

    print("\nProcessing complete! Enhanced images and metrics saved to Google Drive.")

if __name__ == "__main__":
    main()