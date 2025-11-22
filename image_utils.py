import numpy as np
import math
import matplotlib.pyplot as plt


def adjust_brightness(image, value):
    output = image.astype(np.int16) + value
    output = np.clip(output, 0, 255)
    return output.astype(np.uint8)


def adjust_contrast(image, factor):
    output = factor * (image.astype(np.float32) - 128) + 128
    output = np.clip(output, 0, 255)
    return output.astype(np.uint8)


def image_negative(image):
    return 255 - image


def threshold_image(image, threshold):
    return np.where(image > threshold, 255, 0).astype(np.uint8)


def calculate_histogram(image):
    histogram = [0] * 256
    for pixel_value in range(256):
        histogram[pixel_value] = np.sum(image == pixel_value)
    return histogram


def calculate_statistics(image):
    mean = np.mean(image)
    std = np.std(image)
    min_val = np.min(image)
    max_val = np.max(image)

    histogram = calculate_histogram(image)
    total_pixels = image.shape[0] * image.shape[1]
    entropy = 0.0

    for count in histogram:
        if count > 0:
            probability = count / total_pixels
            entropy -= probability * math.log2(probability)

    return {
        'mean': mean,
        'std': std,
        'entropy': entropy,
        'min': min_val,
        'max': max_val
    }


def plot_histogram(image, title="Histogram"):
    histogram = calculate_histogram(image)
    plt.figure(figsize=(10, 4))
    plt.bar(range(256), histogram, color='gray', alpha=0.7)
    plt.title(title)
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.xlim(0, 255)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    return plt


def contrast_stretching(image):
    min_val = np.min(image)
    max_val = np.max(image)

    if max_val == min_val:
        return image

    stretched = ((image.astype(np.float32) - min_val) / (max_val - min_val)) * 255
    return stretched.astype(np.uint8)


def plot_comparison(original, processed, original_title, processed_title):
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    axes[0, 0].imshow(original, cmap='gray')
    axes[0, 0].set_title(original_title, fontsize=12, pad=10)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(processed, cmap='gray')
    axes[0, 1].set_title(processed_title, fontsize=12, pad=10)
    axes[0, 1].axis('off')

    orig_hist = calculate_histogram(original)
    proc_hist = calculate_histogram(processed)

    axes[1, 0].bar(range(256), orig_hist, color='blue', alpha=0.7, width=1.0)
    axes[1, 0].set_title(f'{original_title} - Histogram', fontsize=12, pad=10)
    axes[1, 0].set_xlabel('Piksel Değeri', fontsize=10)
    axes[1, 0].set_ylabel('Frekans', fontsize=10)
    axes[1, 0].set_xlim(0, 255)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].tick_params(labelsize=8)

    axes[1, 1].bar(range(256), proc_hist, color='red', alpha=0.7, width=1.0)
    axes[1, 1].set_title(f'{processed_title} - Histogram', fontsize=12, pad=10)
    axes[1, 1].set_xlabel('Piksel Değeri', fontsize=10)
    axes[1, 1].set_ylabel('Frekans', fontsize=10)
    axes[1, 1].set_xlim(0, 255)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].tick_params(labelsize=8)

    plt.subplots_adjust(wspace=0.3, hspace=0.4)
    plt.tight_layout(pad=3.0)
    return plt


def histogram_equalization(image):
    histogram = calculate_histogram(image)
    total_pixels = image.shape[0] * image.shape[1]

    cumulative_hist = [0] * 256
    cumulative_hist[0] = histogram[0]

    for i in range(1, 256):
        cumulative_hist[i] = cumulative_hist[i - 1] + histogram[i]

    transformation = [0] * 256
    for i in range(256):
        transformation[i] = round(255 * cumulative_hist[i] / total_pixels)

    equalized_image = np.zeros_like(image)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            equalized_image[i, j] = transformation[image[i, j]]

    return equalized_image


def gamma_correction(image, gamma):
    normalized = image.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma)
    output = corrected * 255
    return output.astype(np.uint8)


def plot_gamma_comparison(image, gamma_values):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()

    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original (Gamma=1.0)')
    axes[0].axis('off')

    gamma_images = []
    for gamma in gamma_values:
        if gamma == 1.0:
            continue
        gamma_image = gamma_correction(image, gamma)
        gamma_images.append(gamma_image)

    for i, (gamma, gamma_img) in enumerate(zip([g for g in gamma_values if g != 1.0], gamma_images)):
        axes[i + 1].imshow(gamma_img, cmap='gray')
        axes[i + 1].set_title(f'Gamma = {gamma}')
        axes[i + 1].axis('off')

    for i in range(len(gamma_images) + 1, 6):
        axes[i].axis('off')

    plt.tight_layout()
    return plt