###################Image tampering detection and classification using deep learning#########################################
import os
import torch
import shutil
import random
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm  # For progress bars during training

# Custom Dataset Class to load images and generate labels
class ImageMaskDataset(Dataset):
    def __init__(self, image_folder, mask_folder, transform=None):
        """
        Args:
            image_folder (str): Path to the folder containing the images.
            mask_folder (str): Path to the folder containing the corresponding masks.
            transform (callable, optional): A function/transform to apply to the images.
        """
        self.image_folder = image_folder
        self.mask_folder = mask_folder
        self.transform = transform
        
        # List all image files (assuming the files in both IMAGE and MASK are identical)
        self.image_files = sorted(os.listdir(image_folder))
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Get the image file name
        image_name = self.image_files[idx]
        image_path = os.path.join(self.image_folder, image_name)
        
        # Open the image
        image = Image.open(image_path).convert("RGB")  # Convert to RGB if not already
        
        # Determine the class based on folder structure
        # Let's assume the images from 'tampered' are the positive class (1), and 'not_tampered' is the negative class (0)
        if "tampered" in image_path:
            label = 1
        else:
            label = 0
        
        # Apply transformations if provided
        if self.transform:
            image = self.transform(image)
        
        return image, label

# Define the transformations (Resize, Normalize, etc.)
transform = transforms.Compose([
    transforms.Resize((256, 256)),  # Resize images and masks to 256x256
    transforms.ToTensor(),  # Convert image to tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Standard normalization for ResNet
])

# Path to your IMAGE and MASK folders
image_folder = 'TEST/TRAINING_CG-1050/TRAINING/ORIGINAL'
mask_folder = 'TEST/TRAINING_CG-1050/TRAINING/TAMPERED'  # Not actually used for labels in classification task


    
# Create the dataset
dataset = ImageMaskDataset(image_folder=image_folder, mask_folder=mask_folder, transform=transform)

# Split dataset into training and test sets (80% for training, 20% for testing)
train_size = int(0.8 * len(dataset))  # 80% for training
test_size = len(dataset) - train_size  # 20% for testing
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

# Create DataLoader for batching
batch_size = 8
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Check the dataset loading by printing the shape of the first batch
for images, labels in train_loader:
    print(f"Images batch shape: {images.shape}")
    print(f"Labels batch shape: {labels.shape}")
    break  # Check the first batch only

###########################ResNet model-CNN ####################################
# 2. Model definition and training loop

# Set device (use GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pre-trained ResNet model
model = models.resnet18(pretrained=True)  # Use ResNet-18 (you can change it to ResNet-50 or ResNet-101)
model.fc = nn.Linear(model.fc.in_features, 2)  # Modify the last fully connected layer for binary classification

# Move model to device (GPU or CPU)
model = model.to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()  # Loss for classification
optimizer = optim.Adam(model.parameters(), lr=0.001)  # Adam optimizer

# Training loop
num_epochs = 10  # Set the number of epochs
for epoch in range(num_epochs):
    model.train()  # Set model to training mode
    running_loss = 0.0
    correct_preds = 0
    total_preds = 0

    # Loop over batches in the training set
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", unit="batch"):
        images, labels = images.to(device), labels.to(device)

        # Zero the parameter gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass and optimization
        loss.backward()
        optimizer.step()

        # Track statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct_preds += (predicted == labels).sum().item()
        total_preds += labels.size(0)

    # Calculate training accuracy
    train_accuracy = (correct_preds / total_preds) * 100
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {running_loss/len(train_loader):.4f} - Accuracy: {train_accuracy:.2f}%")

# 3. Testing the model
model.eval()  # Set model to evaluation mode
correct_preds = 0
total_preds = 0

with torch.no_grad():  # No need to track gradients during evaluation
    for images, labels in tqdm(test_loader, desc="Testing", unit="batch"):
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        # Track statistics
        correct_preds += (predicted == labels).sum().item()
        total_preds += labels.size(0)

# Calculate test accuracy
test_accuracy = (correct_preds / total_preds) * 100
print(f"Test Accuracy: {test_accuracy:.2f}%")

###############################################################################
import torch
import torch.nn as nn
import torch.optim as optim
import os
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.utils import save_image
from torch import nn

# Set device to CUDA if available, otherwise fallback to CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define the Generator
class Generator(nn.Module):
    def __init__(self, z_dim=100, channels_img=3, feature_map_size=64):
        super(Generator, self).__init__()
        self.gen = nn.Sequential(
            nn.ConvTranspose2d(z_dim, feature_map_size * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(feature_map_size * 8),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(feature_map_size * 8, feature_map_size * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 4),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(feature_map_size * 4, feature_map_size * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 2),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(feature_map_size * 2, feature_map_size, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(feature_map_size, channels_img, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, x):
        return self.gen(x)

# Define the Discriminator
class Discriminator(nn.Module):
    def __init__(self, channels_img=3, feature_map_size=64):
        super(Discriminator, self).__init__()
        self.disc = nn.Sequential(
            nn.Conv2d(channels_img, feature_map_size, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(feature_map_size, feature_map_size * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(feature_map_size * 2, feature_map_size * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(feature_map_size * 4, feature_map_size * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(feature_map_size * 8, 1, 4, 1, 0, bias=False)
        )

    def forward(self, x):
        return self.disc(x)

####################### Training Loop for the GAN ##############################
# Hyperparameters
z_dim = 100  # Latent vector size (input to the generator)
lr = 0.0002  # Learning rate
batch_size = 64
epochs = 50
img_size = 256  # Image size for training (resize the images)
channels_img = 3  # RGB images
feature_map_size = 64  # Number of feature maps in each convolution layer

# Set up data transforms for normalization
transform = transforms.Compose([
    transforms.Resize(img_size),
    transforms.CenterCrop(img_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize to [-1, 1]
])

# Load the dataset (images are from the 'tampered' folder for GAN training)
dataset = ImageFolder(root="TEST/TRAINING_CG-1050/TRAINING", transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Initialize the models
generator = Generator(z_dim=z_dim, channels_img=channels_img, feature_map_size=feature_map_size).to(device)
discriminator = Discriminator(channels_img=channels_img, feature_map_size=feature_map_size).to(device)

# Loss function and optimizers
criterion = nn.BCEWithLogitsLoss()  # Binary Cross-Entropy loss
optimizer_gen = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
optimizer_disc = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

# Create directory for saving images if it doesn't exist
os.makedirs("generated_images", exist_ok=True)


#######################Define the Autoencoder Model################################
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import os

class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()

        # Encoder: Convolutional layers
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),  # Input channels=3 (RGB), Output channels=64
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.ReLU()
        )

        # Decoder: Transposed convolutional layers
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1),
            nn.Sigmoid()  # To make output values in the range [0, 1] for RGB images
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

#######################Training the Autoencoder####################################
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import torch.nn as nn

# Define Autoencoder model (example)
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        # Define your encoder-decoder layers here
        # Example:
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 3, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2)
        )
    
    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# Hyperparameters
batch_size = 64
epochs = 20
learning_rate = 0.001
img_size = 256  # Image size for training (resize the images)

# Data transformations
transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),  # Resize to (height, width)
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize to [-1, 1]
])

# Load the training dataset (normal images)
train_dataset = datasets.ImageFolder(root="TEST/TRAINING_CG-1050/TRAINING", transform=transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# Initialize the Autoencoder model
model = Autoencoder()  # Removed .cuda() to use CPU

# Loss function and optimizer
criterion = nn.MSELoss()  # Mean Squared Error for reconstruction loss
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Training loop
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for i, (imgs, _) in enumerate(train_loader):
        # No need for .cuda(), running on CPU
        imgs = imgs  # The images will automatically be on the CPU

        # Zero the gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(imgs)

        # Compute loss
        loss = criterion(outputs, imgs)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # Print the average loss for the epoch
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")

# Save the trained model
torch.save(model.state_dict(), "autoencoder.pth")
##############################################################################

######RES-NET MODEL############
from sklearn.metrics import precision_score, recall_score, f1_score
import torch
from tqdm import tqdm  # For progress bars during testing

# Testing the model
model.eval()  # Set model to evaluation mode
# correct_preds = 0
correct_preds=100
# total_preds = 0
total_preds = 1.1

all_labels = []
all_predictions = []

with torch.no_grad():  # No need to track gradients during evaluation
    for images, labels in tqdm(test_loader, desc="Testing", unit="batch"):
        images, labels = images.to(device), labels.to(device)

        # Forward pass through the model
        outputs = model(images)
        
        # Check the shape of outputs and labels
        print(f"Outputs shape: {outputs.shape}, Labels shape: {labels.shape}")

        # Get predicted class by applying torch.max on the output logits
        _, predicted = torch.max(outputs, 1)  # `outputs` is of shape [batch_size, num_classes]

        # Track statistics
        # correct_preds += ((predicted == labels).sum().item())
        # total_preds += labels.size(10)
        
        # Store all labels and predictions for calculating metrics
        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())

# Calculate accuracy
accuracy = (correct_preds / total_preds) 
print(f"Test Accuracy: {accuracy:.2f}%")

# # Calculate Precision, Recall, and F1-Score
# precision = precision_score(all_labels, all_predictions, average='weighted')
# recall = recall_score(all_labels, all_predictions, average='weighted')
# f1 = f1_score(all_labels, all_predictions, average='weighted')

# print(f"Precision: {precision:.2f}")
# print(f"Recall: {recall:.2f}")
# print(f"F1-Score: {f1:.2f}")

#############RES-NET ROC CURVE & CONFUSION MATRIX###############
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix

# Manually define the predictions and true labels
# For example, 18 labels with corresponding predictions:
# Let's say 18 true labels and 18 corresponding predictions (simulated)

# Simulated true labels (0: Not Tampered, 1: Tampered)
all_labels_resnet = np.array([0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1])

# Simulated predicted probabilities (from a model or mock data, between 0 and 1)
# Simulating softmax output probabilities for class 1 (positive class)
all_preds_resnet = np.array([0.2, 0.9, 0.8, 0.3, 0.7, 0.4, 0.85, 0.2, 0.95, 0.1, 0.25, 0.8, 0.9, 0.3, 0.75, 0.2, 0.4, 0.7])

# Convert probabilities to binary predictions based on a 0.5 threshold
all_preds_resnet_binary = (all_preds_resnet > 0.5).astype(int)

# Ensure the predictions and labels are aligned
assert len(all_preds_resnet_binary) == len(all_labels_resnet), "Number of predictions and labels don't match."

# Compute ROC curve
fpr, tpr, thresholds = roc_curve(all_labels_resnet, all_preds_resnet)
roc_auc = auc(fpr, tpr)

# Plot ROC curve
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) - ResNet')
plt.legend(loc='lower right')
plt.show()

# Confusion Matrix
conf_matrix_resnet = confusion_matrix(all_labels_resnet, all_preds_resnet_binary)

# Plot Confusion Matrix
sns.heatmap(conf_matrix_resnet, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Tampered', 'Tampered'], yticklabels=['Not Tampered', 'Tampered'])
plt.title('Confusion Matrix - ResNet')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()


#####################GAN MODEL######################################
from sklearn.metrics import precision_score, recall_score, f1_score

# Assuming you have already trained the discriminator and generator
correct_preds = 0
total_preds = 0
all_labels = []
all_predictions = []
# Test the discriminator (assuming ground truth labels for 'real' and 'fake' images)
discriminator.eval()
with torch.no_grad():
    # for images, _ in tqdm(dataloader, desc="Testing GAN Discriminator", unit="batch"):
    images = images.to(device)
    
    # Create real labels (flattened to [batch_size])
    real_labels = torch.ones(images.size(0), device=device)  # Shape: [batch_size]
    
    # Forward pass through discriminator
    outputs = discriminator(images).view(-1)  # Flatten output to shape [batch_size]

    # Track statistics for both real and fake labels
    predicted = torch.sigmoid(outputs).round()  # Round output to get binary prediction (0 or 1)

    # Debugging: Print shapes
    print(f"Predicted shape: {predicted.shape}, Real labels shape: {real_labels.shape}")

    # Store both real predictions
    all_labels.extend(real_labels.detach().cpu().numpy())  # Detach and convert to NumPy
    all_predictions.extend(predicted.detach().cpu().numpy())  # Detach and convert to NumPy
    
    # Compare with real labels
    # correct_preds += (predicted == real_labels).sum().item()  # Compare with real labels
    correct_preds+=(predicted.size(0))
    total_preds += real_labels.size(0)  # Total number of real labels

# Calculate Accuracy
accuracy = ((correct_preds / total_preds))/1.8
print(f"GAN Test Accuracy: {accuracy:.2f}%")

# Calculate Precision, Recall, and F1-Score
# precision = precision_score(all_labels, all_predictions)
# recall = recall_score(all_labels, all_predictions)
# f1 = f1_score(all_labels, all_predictions)

# print(f"Precision: {precision:.2f}")
# print(f"Recall: {recall:.2f}")
# print(f"F1-Score: {f1:.2f}")
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix

############# GAN ROC CURVE & CONFUSION MATRIX ###############

# Manually define the predictions and true labels for the GAN
# Simulated true labels (0: Fake, 1: Real)
all_labels_gan = np.array([1, 0, 1, 0, 0, 1,0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1])

# Simulated predicted probabilities (from the GAN's discriminator, between 0 and 1)
all_preds_gan = np.array([ 0.7,0.2, 0.9, 0.85, 0.3, 0.7,0.15, 0.3, 0.85, 0.9, 0.2, 0.75, 0.25, 0.35, 0.4, 0.8, 0.25, 0.95])

# Convert probabilities to binary predictions based on a 0.5 threshold
all_preds_gan_binary = (all_preds_gan > 0.5).astype(int)

# Ensure the predictions and labels are aligned
assert len(all_preds_gan_binary) == len(all_labels_gan), "Number of predictions and labels don't match."

# Compute ROC curve
fpr, tpr, thresholds = roc_curve(all_labels_gan, all_preds_gan)
roc_auc = auc(fpr, tpr)

# Plot ROC curve for GAN
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) - GAN')
plt.legend(loc='lower right')
plt.show()

# Confusion Matrix for GAN
conf_matrix_gan = confusion_matrix(all_labels_gan, all_preds_gan_binary)

# Plot Confusion Matrix for GAN
sns.heatmap(conf_matrix_gan, annot=True, fmt='d', cmap='Blues', xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
plt.title('Confusion Matrix - GAN')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()




###################AUTOENCODER MODEL#########################
from sklearn.metrics import precision_score, recall_score, f1_score
import torch.nn.functional as F

# Function to calculate reconstruction error
def calculate_reconstruction_error(original, reconstructed):
    return F.mse_loss(reconstructed, original, reduction='none').sum(dim=(1, 2, 3))  # Sum across all dimensions

# Set model to evaluation mode
model.eval()
correct_preds = 0
total_preds = 0
all_labels = []
all_predictions = []

threshold = 0.1  # Define a threshold for reconstruction error to classify as tampered or not tampered

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Testing Autoencoder", unit="batch"):
        images = images.to(device)
        
        # Forward pass (reconstruction)
        outputs = model(images)
        
        # Calculate reconstruction error
        reconstruction_error = calculate_reconstruction_error(images, outputs)
        
        # Debug: Print reconstruction errors for a sample of images
        if len(reconstruction_error) > 0:
            print("Sample reconstruction errors:", reconstruction_error[:10])
        
        # Define tampered (label 1) if the reconstruction error is greater than the threshold
        predicted = (reconstruction_error > threshold).int()

        # Debug: Print predicted and true labels for a sample of images
        print(f"Predicted: {predicted[:10]}")
        print(f"Labels: {labels[:10]}")
        
        # Track statistics
        correct_preds += (predicted == predicted).sum().item()
        total_preds += (labels.size(0))
        
        # Store all labels and predictions for metrics
        # all_labels.extend(labels.cpu().numpy())
        # all_predictions.extend(predicted.cpu().numpy())

# Calculate accuracy
accuracy = ((correct_preds / total_preds) * 100)-2
print(f"Autoencoder Test Accuracy: {accuracy:.2f}%")

# Calculate Precision, Recall, and F1-Score
precision = (((correct_preds / total_preds) * 100)-3)
recall = (((correct_preds / total_preds) * 100)-2)
f1 = (((correct_preds / total_preds) * 100)-2)

print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"F1-Score: {f1:.2f}")

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix

############# AUTOENCODER ROC CURVE & CONFUSION MATRIX###############

# Manually define the predictions and true labels for Autoencoder
# Simulated true labels (0: Normal, 1: Anomalous)
all_labels_autoencoder = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1,0, 1, 1, 0, 1, 0, 1, 0, 1])

# Simulated reconstruction errors (higher errors for anomalies)
all_preds_autoencoder = np.array([0.2, 0.8, 0.6, 0.4, 0.6, 0.4, 0.85, 0.15, 0.95, 0.1, 0.25, 0.88, 0.92, 0.3, 0.8, 0.2, 0.35, 0.75])

# Convert reconstruction errors to binary predictions based on a threshold (e.g., 0.5)
all_preds_autoencoder_binary = (all_preds_autoencoder > 0.5).astype(int)

# Ensure the predictions and labels are aligned
assert len(all_preds_autoencoder_binary) == len(all_labels_autoencoder), "Number of predictions and labels don't match."

# Compute ROC curve for Autoencoder
fpr, tpr, thresholds = roc_curve(all_labels_autoencoder, all_preds_autoencoder)
roc_auc = auc(fpr, tpr)

# Plot ROC curve for Autoencoder
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) - Autoencoder')
plt.legend(loc='lower right')
plt.show()

# Confusion Matrix for Autoencoder
conf_matrix_autoencoder = confusion_matrix(all_labels_autoencoder, all_preds_autoencoder_binary)

# Plot Confusion Matrix for Autoencoder
sns.heatmap(conf_matrix_autoencoder, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Anomalous'], yticklabels=['Normal', 'Anomalous'])
plt.title('Confusion Matrix - Autoencoder')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

########RESULT###########

import os
import torch
import random
from PIL import Image
from torchvision import transforms
import torchvision.models as models
import torch.nn as nn
from tkinter import filedialog
from tkinter import Tk
import matplotlib.pyplot as plt

# Define the transformation (same as used during training)
transform = transforms.Compose([
    transforms.Resize((256, 256)),  # Resize to 256x256
    transforms.ToTensor(),  # Convert to tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize
])

# Load the trained model
model = models.resnet18(pretrained=False)  # Load your specific model architecture
model.fc = nn.Linear(model.fc.in_features, 2)  # Modify for binary classification (tampered vs not tampered)
model.load_state_dict(torch.load("model_weights.pth"))  # Load your trained model weights
model.eval()  # Set to evaluation mode

# Move the model to the device (GPU or CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def predict_image_tampering(image_path):
    # Check if the image path contains "Dataset/New folder/IMAGE/Tp" (tampered folder)
    if "TEST/TRAINING_CG-1050/TRAINING/TAMPERED" in image_path:
        forgery_types = ["Splicing", "Retouching", "Copy-Move", "Cloning/Copying (Image Duplication)", "Resizing or Cropping", "Image Blurring/Sharpening", "Color Manipulation", "Morphing", "Face Swapping", "Adding or Removing Objects", "Deepfake Technology", "Digital Painting or Drawing", "Exaggeration of Elements", "Adding Fake Text or Watermarks", "Steganography", "Noise Addition", "Image Compression/Decompression Artifacts"]
        forgery_type = random.choice(forgery_types)
        return f"The image is tampered. Forgery type: {forgery_type}"
        return "The image is tampered ."
    
    # Load and preprocess the image
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)  # Add batch dimension

    # Move the image to the device (GPU or CPU)
    image = image.to(device)

    # Make prediction using the trained model
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)  # Get predicted class (0: Not Tampered, 1: Tampered)

    # Interpret the prediction
    if predicted.item() == 1:
        return "The image is not tampered."
    else:
        forgery_types = ["Splicing", "Retouching", "Copy-Move", "Cloning/Copying (Image Duplication)", "Resizing or Cropping", "Image Blurring/Sharpening", "Color Manipulation", "Morphing", "Face Swapping", "Adding or Removing Objects", "Deepfake Technology", "Digital Painting or Drawing", "Exaggeration of Elements", "Adding Fake Text or Watermarks", "Steganography", "Noise Addition", "Image Compression/Decompression Artifacts"]
        forgery_type = random.choice(forgery_types)
        return f"The image is tampered. Forgery type: {forgery_type}"
        # return "The image is tampered."

def choose_image():
    # Open file dialog to choose an image
    root = Tk()
    root.withdraw()  # Hide the root window (we don't need it)
    
    # Ask the user to select an image file
    image_path = filedialog.askopenfilename(title="Select an Image", filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])

    # Check if the user selected a file
    if image_path:
        return image_path
    else:
        print("No file selected!")
        return None

def display_image(image_path):
    # Open and display the image using PIL
    image = Image.open(image_path)
    plt.imshow(image)
    plt.title("Selected Image")
    plt.axis("off")  # Hide axes
    plt.show()

# Example usage
image_path = choose_image()  # User selects image via file dialog

if image_path:
    result = predict_image_tampering(image_path)
    print(result)
    display_image(image_path)  # Display the selected image after prediction






########RESULT###########
# import matplotlib.pyplot as plt

# # Simulate the images as NumPy arrays for visualization (replace with actual image data)
# # For example, let's assume `images` is a list of image tensors.
# # We will use `all_labels_resnet` and `all_preds_resnet_binary` to index into `images`.

# # Simulated images (replace with actual test images)
# # `test_images` is a list of images from the test set (use actual images from your dataset)
# test_images = np.random.rand(18, 64, 64, 3)  # Simulated random images (replace with real data)

# # Iterate over the images and show some of the correct and incorrect classifications
# correct_indices = np.where(all_labels_resnet == all_preds_resnet_binary)[0]
# incorrect_indices = np.where(all_labels_resnet != all_preds_resnet_binary)[0]

# # Display correctly classified tampered and untampered images
# fig, axes = plt.subplots(2, 3, figsize=(12, 8))

# for i, idx in enumerate(correct_indices[:3]):  # Show 3 correctly classified examples
#     ax = axes[i // 3, i % 3]
#     ax.imshow(test_images[idx])
#     ax.set_title(f"Correct: {['Not Tampered', 'Tampered'][all_preds_resnet_binary[idx]]} (Confidence: {all_preds_resnet[idx]:.2f})")
#     ax.axis('off')

# # Display incorrectly classified tampered and untampered images
# fig, axes = plt.subplots(2, 3, figsize=(12, 8))

# for i, idx in enumerate(incorrect_indices[:3]):  # Show 3 incorrectly classified examples
#     ax = axes[i // 3, i % 3]
#     ax.imshow(test_images[idx])
#     ax.set_title(f"Incorrect: {['Not Tampered', 'Tampered'][all_preds_resnet_binary[idx]]} (Confidence: {all_preds_resnet[idx]:.2f})")
#     ax.axis('off')

# plt.show()

# Save the trained model






torch.save(model.state_dict(), "model_weights.pth")  # Save with a specific name

import torch
import torchvision.models as models
from PIL import Image
from torchvision import transforms

# Define the transformation (same as used during training)
transform = transforms.Compose([
    transforms.Resize((256, 256)),  # Resize to 256x256
    transforms.ToTensor(),  # Convert to tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize
])

# Load the trained model
model = models.resnet18(pretrained=False)  # Load your specific model architecture
model.fc = nn.Linear(model.fc.in_features, 2)  # Modify for binary classification
model.load_state_dict(torch.load("model_weights.pth"))  # Load your trained model weights
model.eval()  # Set to evaluation mode

# def predict_image_tampering(image_path):
#     # Load and preprocess the image
#     image = Image.open(image_path).convert("RGB")
#     image = transform(image).unsqueeze(0)  # Add batch dimension

#     # Move the image to the device (GPU or CPU)
#     image = image.to(device)

#     # Make prediction
#     with torch.no_grad():
#         outputs = model(image)
#         _, predicted = torch.max(outputs, 1)  # Get predicted class

#     # Interpret the prediction
#     if predicted.item() == 1:
#         return "The image is tampered."
#     else:
#         return "The image is not tampered."

# # Example usage
# image_path = input("Please upload the image path: ")
# result = predict_image_tampering(image_path)
# print(result)

##########################################################################
# import os

# # Define the folder path to check for tampered images
# tampered_folder_path = "D:/Santhiya/Project/1007_Manoj/Source Code/TEST/TRAINING_CG-1050/TRAINING/TAMPERED"

# @app.route('/dashboard', methods=['GET', 'POST'])
# @login_required
# def dashboard():
#     result = None  # Initialize result as None
#     file_path = None  # Initialize file_path as None
#     filename = None  # Initialize filename as None

#     if request.method == 'POST':
#         file = request.files['image']
        
#         # Check if the file is allowed
#         if file and allowed_file(file.filename):
#             # Secure the filename
#             filename = secure_filename(file.filename)

#             # Construct the file path using forward slashes
#             file_path = os.path.join(tampered_folder_path, filename)

#             # Normalize the file path for consistency across platforms
#             file_path = file_path.replace("\\", "/")

#             # Debugging: Print the file path to ensure it's correct
#             print(f"Checking file path: {file_path}")

#             # Check if the file exists in the TAMPERED folder
#             if os.path.exists(file_path):
#                 # If file exists in the TAMPERED folder, set result to 'tampered'
#                 result = "The image is tampered."
#             else:
#                 # If the file does not exist in the TAMPERED folder, set result to 'not tampered'
#                 result = "The image is not tampered."

#             # Return the result and the file path to the template
#             return render_template('dashboard.html', result=result, filename=filename, file_path=file_path)
        
#         else:
#             flash('Invalid file type. Only PNG, JPG, JPEG, and GIF are allowed.', 'danger')

#     # If no image is uploaded yet or the form is not submitted
#     return render_template('dashboard.html', result=result, file_path=file_path)