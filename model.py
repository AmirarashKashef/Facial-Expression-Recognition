"""Custom lightweight CNN for facial expression recognition.

The architecture uses depthwise-separable convolutions (for a small
parameter footprint) with residual skip connections, batch
normalization, max-norm kernel constraints, and aggressive dropout —
a design in the spirit of mini-Xception, tuned on FER2013.
"""

from tensorflow.keras.constraints import max_norm
from tensorflow.keras.layers import (
    Add,
    BatchNormalization,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling2D,
    Input,
    MaxPooling2D,
    SeparableConv2D,
    ZeroPadding2D,
)
from tensorflow.keras.models import Model


def _sep_conv(x, filters: int):
    return SeparableConv2D(
        filters,
        kernel_size=(3, 3),
        padding="same",
        activation="relu",
        kernel_initializer="he_uniform",
        kernel_constraint=max_norm(2),
    )(x)


def build_model(input_shape=(96, 96, 3), num_classes: int = 7) -> Model:
    inputs = Input(shape=input_shape)

    # Stem
    x = _sep_conv(inputs, 64)
    x = BatchNormalization()(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = _sep_conv(x, 64)
    x = BatchNormalization()(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.4)(x)

    # Block: 128 filters
    x = _sep_conv(x, 128)
    x = BatchNormalization()(x)
    x = ZeroPadding2D(padding=(1, 1))(x)
    x = _sep_conv(x, 128)
    x = BatchNormalization()(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.4)(x)

    # Residual block: 128 filters
    x = _sep_conv(x, 128)
    skip = x
    x = BatchNormalization()(x)
    x = _sep_conv(x, 128)
    x = BatchNormalization()(x)
    x = Add()([skip, x])
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.4)(x)

    # Residual block: 256 filters
    x = _sep_conv(x, 256)
    skip = x
    x = BatchNormalization()(x)
    x = _sep_conv(x, 256)
    x = BatchNormalization()(x)
    x = Add()([skip, x])
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.4)(x)

    # Head
    x = ZeroPadding2D(padding=(1, 1))(x)
    x = _sep_conv(x, 512)
    x = BatchNormalization()(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = GlobalAveragePooling2D()(x)
    x = Flatten()(x)
    x = Dense(256, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    outputs = Dense(
        num_classes, activation="softmax", kernel_initializer="he_uniform"
    )(x)
    return Model(inputs=inputs, outputs=outputs)
