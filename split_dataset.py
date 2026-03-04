import os
import random
import shutil

SOURCE_DIR = 'dataset'
TARGET_DIR = 'split_dataset'

CLASSES = ['garbage', 'clean']
SPLIT_RATIOS = {'train': 0.7, 'valid': 0.15, 'test': 0.15}

for split in SPLIT_RATIOS.keys():
    for cls in CLASSES:
        os.makedirs(os.path.join(TARGET_DIR, split, cls), exist_ok=True)

for cls in CLASSES:
    src_folder = os.path.join(SOURCE_DIR, cls)
    images = os.listdir(src_folder)
    random.shuffle(images)
    total = len(images)

    train_end = int(total * SPLIT_RATIOS['train'])
    valid_end = train_end + int(total * SPLIT_RATIOS['valid'])

    splits = {
        'train': images[:train_end],
        'valid': images[train_end:valid_end],
        'test': images[valid_end:]
    }

    for split, split_images in splits.items():
        for img in split_images:
            shutil.copy(os.path.join(src_folder, img),
                        os.path.join(TARGET_DIR, split, cls, img))

print("✅ Dataset split completed! Check 'split_dataset/' folder.")
