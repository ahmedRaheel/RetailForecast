import tensorflow as tf

import tensorflow as tf

def create_model(input_size):

    model = tf.keras.Sequential([

        tf.keras.layers.Input(
            shape=(7, input_size)
        ),

        tf.keras.layers.LSTM(64),

        tf.keras.layers.Dense(
            32,
            activation="relu"
        ),

        tf.keras.layers.Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    return model