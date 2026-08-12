"""Directory-based data generators for expression datasets.

Any dataset arranged as one folder per emotion class works:

    dataset_root/
    ├── train/{Angry,Disgust,Fear,Happy,Neutral,Sad,Surprise}/
    └── test/{...}/
"""

from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = 96
BATCH_SIZE = 32


def get_generator(dataset_dir: str, augment: bool = False,
                  shuffle: bool = True):
    """Build a directory iterator.

    Set ``shuffle=False`` for any generator used to compute confusion
    matrices or classification reports, so predictions stay aligned
    with ``generator.classes``.
    """
    if augment:
        datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
        )
    else:
        datagen = ImageDataGenerator(rescale=1.0 / 255)

    return datagen.flow_from_directory(
        dataset_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="rgb",
        shuffle=shuffle,
        class_mode="categorical",
        batch_size=BATCH_SIZE,
    )
