from tensorflow import keras
from keras.datasets import mnist
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = mnist.load_data()

n_data = 263

sample = x_train[n_data]
plt.imshow(sample,cmap='gray')
print('label : ', y_train[n_data],'\n')

x_train.shape

x_test.shape

import tensorflow as tf
import numpy as np

dim_user = 8

x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

x_train = tf.image.resize(x_train, [dim_user,dim_user])
x_test = tf.image.resize(x_test, [dim_user,dim_user])

x_train = np.array(x_train[:,:,:,0])
x_test = np.array(x_test[:,:,:,0])

print(x_train.shape)

x_train = x_train.reshape(60000, dim_user*dim_user)
x_test = x_test.reshape(10000, dim_user*dim_user)
x_train = x_train.astype('float32')
x_test = x_test.astype('float32')

x_train /= 255
x_test /= 255

from tensorflow.keras import layers,Input
from keras.models import Sequential
from keras.layers import Dense,Input,BatchNormalization,LayerNormalization,Activation

num_classes = 10

model = Sequential()
model.add(Input(shape=dim_user*dim_user))
model.add(Dense(24, activation='relu'))
model.add(Dense(num_classes, activation='softmax'))

model.summary()

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

batch_size = 256
epochs = 50
history = model.fit(x_train, y_train,
                    epochs=epochs,
                    validation_split=0.2)

scores, acc = model.evaluate(x_test, y_test, verbose=0)
print('Test loss:', scores)
print('Test accuracy:', acc)

W1 = np.array(model.weights[0])
W1B = np.array(model.weights[1])
W2 = np.array(model.weights[2])
W2B =np.array(model.weights[3])

print(W1.shape)
print(W1B.shape)
print(W2.shape)
print(W2B.shape)

from numpy import asarray
from numpy import savetxt

savetxt('W1.csv', W1, delimiter=',')
savetxt('W1B.csv', W1B, delimiter=',')
savetxt('W2.csv', W2, delimiter=',')
savetxt('W2B.csv', W2B, delimiter=',')

savetxt('xtest1.txt', x_test[:,:], delimiter=',')
savetxt('ytest1.txt', y_test, delimiter=',')

model.save("mlp_mnist_v1.h5")

keras.utils.plot_model(
    model,
    to_file="model.png",
    show_shapes=1,
    show_dtype=1,
    show_layer_names=1,
    rankdir="TB",
    expand_nested=1,
    dpi=90,
    show_layer_activations=1,
    show_trainable=1
)

history = history.history
val_loss = history['val_loss']
val_accuracy = history['val_accuracy']
losses = history['loss']
accuracies = history['accuracy']
import matplotlib.pyplot as plt

def plot_history(net_history):
  plt.figure(1)
  plt.xlabel('Epochs')
  plt.ylabel('Loss')
  plt.plot(losses)
  plt.plot(val_loss)
  plt.legend(['loss','val_loss'])
  plt.figure(2)
  plt.xlabel('Epochs')
  plt.ylabel('accuracies')
  plt.plot(accuracies)
  plt.plot(val_accuracy)
  plt.legend(['accuracies','val_accuracy'])
plot_history(history)
plt.show()

from sklearn.metrics import classification_report
import numpy as np

y_pred =  np.argmax(model.predict(x_test),axis=1)
print(classification_report(y_test, y_pred))

from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)
cm_display = ConfusionMatrixDisplay(cm).plot()