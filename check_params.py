import tensorflow as tf

optimizer = tf.keras.optimizers.Adam()

print("Learning rate Adam:")
print(float(optimizer.learning_rate.numpy()))

print("\nPełna konfiguracja Adam:")
print(optimizer.get_config())