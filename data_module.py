

image_height = 150
image_width = 200

# Convert mask to binary mask
def to_binary_mask(mask):
    # Oxford pet trimap: 1 = pet, 2 = background, 3 = border
    return (mask == 1).float()

