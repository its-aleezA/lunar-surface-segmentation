import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


# function to calculate the dice coefficient
def calculate_dice(pred_mask, gt_mask):
    """
    Calculates the Dice Coefficient for a binary mask.
    Formula: (2 * TP) / (FN + 2*TP + FP)
    """
    tp = np.sum((pred_mask == 1) & (gt_mask == 1))
    fp = np.sum((pred_mask == 1) & (gt_mask == 0))
    fn = np.sum((pred_mask == 0) & (gt_mask == 1))
    denominator = fn + (2 * tp) + fp
    return (2 * tp) / denominator if denominator != 0 else 0


def process_lunar_image(img_path, mask_path):
    # loading original image (grayscale) and ground truth mask (color)
    img    = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    gt_bgr = cv2.imread(mask_path)                       # loading as BGR
    gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)     # converting to RGB for color checks

    # pre-processing: blur to reduce lunar surface grain
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # segmentation (sky first, then rocks by size)
    """
    # Check the intensity of the top-left corner
    sample_pixel = img[10, 10]
    print(f"Top-left pixel intensity: {sample_pixel}")

    if sample_pixel < 50:
        # Sky is DARK (Realistic)
        _, sky_mask = cv2.threshold(blurred, 50, 255, cv2.THRESH_BINARY_INV)
    else:
        # Sky is BRIGHT (Dataset specific)
        _, sky_mask = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)
    """
    # sky: brightest region (any pixel brighter than 200)
    _, sky_mask = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)

    # cleaning sky mask: closing small holes
    kernel_lg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    sky_mask   = cv2.morphologyEx(sky_mask, cv2.MORPH_CLOSE, kernel_lg)

    # keeping only the connected region that touches the top row (sky is always at top)
    sky_clean = np.zeros_like(sky_mask)
    num_labels, labels = cv2.connectedComponents(sky_mask)
    for lbl in np.unique(labels[0, :]):          # checking which labels are on the top row
        if lbl != 0:
            sky_clean[labels == lbl] = 255

    # rock region (everything that isn't sky)
    rock_region = cv2.bitwise_not(sky_clean)

    # splitting rocks according to size by connected component area
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(rock_region)

    large_mask = np.zeros_like(img)
    small_mask = np.zeros_like(img)
    area_threshold = 2000           # Pixels — tune if needed

    for i in range(1, num_labels):                             # Skip label 0 (background)
        area     = stats[i, cv2.CC_STAT_AREA]
        blob     = (labels == i).astype(np.uint8) * 255
        if area >= area_threshold:
            large_mask = cv2.bitwise_or(large_mask, blob)     # Large rock
        else:
            small_mask = cv2.bitwise_or(small_mask, blob)     # Small rock

    # GT extraction — fixed color check
    # Use all three channels to avoid false matches
    # Sky = Red  (R high, G low, B low)
    gt_sky = (
        (gt_rgb[:, :, 0] > 200) &
        (gt_rgb[:, :, 1] < 50)  &
        (gt_rgb[:, :, 2] < 50)
    ).astype(np.uint8)

    # Large Rocks = Blue (B high, R low, G low)
    gt_large = (
        (gt_rgb[:, :, 2] > 200) &
        (gt_rgb[:, :, 0] < 50)  &
        (gt_rgb[:, :, 1] < 50)
    ).astype(np.uint8)

    # Small Rocks = Green (G high, R low, B low)
    gt_small = (
        (gt_rgb[:, :, 1] > 200) &
        (gt_rgb[:, :, 0] < 50)  &
        (gt_rgb[:, :, 2] < 50)
    ).astype(np.uint8)

    # converting predicted masks to binary 0/1 to match GT format
    pred_sky   = (sky_clean   > 0).astype(np.uint8)
    pred_large = (large_mask  > 0).astype(np.uint8)
    pred_small = (small_mask  > 0).astype(np.uint8)

    # dice per class
    dice_sky   = calculate_dice(pred_sky,   gt_sky)
    dice_large = calculate_dice(pred_large, gt_large)
    dice_small = calculate_dice(pred_small, gt_small)
    dice_mean  = np.mean([dice_sky, dice_large, dice_small])

    # visualization
    # building a color prediction mask to compare visually with ground truth
    pred_colour = np.zeros((*img.shape, 3), dtype=np.uint8)
    pred_colour[sky_clean   > 0] = [255, 0, 0]    # Sky   → Red
    pred_colour[large_mask  > 0] = [0, 0, 255]    # Large → Blue
    pred_colour[small_mask  > 0] = [0, 255, 0]    # Small → Green

    plt.figure(figsize=(18, 5))

    plt.subplot(1, 6, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original')
    plt.axis('off')

    plt.subplot(1, 6, 2)
    plt.imshow(sky_clean, cmap='gray')
    plt.title('Sky Mask')
    plt.axis('off')

    plt.subplot(1, 6, 3)
    plt.imshow(large_mask, cmap='gray')
    plt.title('Large Rocks')
    plt.axis('off')

    plt.subplot(1, 6, 4)
    plt.imshow(small_mask, cmap='gray')
    plt.title('Small Rocks')
    plt.axis('off')

    plt.subplot(1, 6, 5)
    plt.imshow(pred_colour)
    plt.title('Predicted Mask')
    plt.axis('off')

    plt.subplot(1, 6, 6)
    plt.imshow(gt_rgb)
    plt.title('Ground Truth')
    plt.axis('off')

    plt.suptitle(
        f'Sky: {dice_sky:.3f} | Large: {dice_large:.3f} | Small: {dice_small:.3f} | Mean: {dice_mean:.3f}',
        fontsize=12
    )
    plt.tight_layout()
    plt.show()

    return dice_sky, dice_large, dice_small, dice_mean


# main function
image_folder = 'dataset/images/'
mask_folder  = 'dataset/masks/'

if os.path.exists(image_folder):
    all_scores = []
    for filename in os.listdir(image_folder):
        if filename.endswith(".jpg") or filename.endswith(".png"):
            img_p  = os.path.join(image_folder, filename)
            mask_p = os.path.join(mask_folder, filename)

            d_sky, d_large, d_small, d_mean = process_lunar_image(img_p, mask_p)
            all_scores.append((filename, d_sky, d_large, d_small, d_mean))
            print(f"{filename:30s} | Sky: {d_sky:.4f} | Large: {d_large:.4f} | Small: {d_small:.4f} | Mean: {d_mean:.4f}")
else:
    print("Please ensure the dataset paths are correctly set.")