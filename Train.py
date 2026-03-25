import numpy as np
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
import time
import argparse
from Model import DeepNeuralNetwork

parser = argparse.ArgumentParser(description='Neural Networks from Scratch')
parser.add_argument('--activation', dest='activation', default='sigmoid')
parser.add_argument('--batch_size', dest='batch_size', type=int, default=128)
parser.add_argument('--optimizer', dest='optimizer', default='momentum')
parser.add_argument('--l_rate', dest='l_rate', type=float, default=1e-3)
parser.add_argument('--beta', dest='beta', type=float, default=0.9)
args = parser.parse_args()

def one_hot(x, k, dtype=np.float32):
    x = np.asarray(x).reshape(-1)
    return np.array(x[:, None] == np.arange(k), dtype=dtype)

def main():
    print("Loading data...")
    mnist_data = fetch_openml("mnist_784")

    x = mnist_data["data"].to_numpy()
    y = mnist_data["target"].to_numpy()

    print("Preprocessing data...")
    x = x / 255.0

    num_labels = 10
    y_new = one_hot(y.astype('int32'), num_labels)

    train_size = 60000
    x_train, x_test = x[:train_size], x[train_size:]
    y_train, y_test = y_new[:train_size], y_new[train_size:]

    shuffle_index = np.random.permutation(train_size)
    x_train, y_train = x_train[shuffle_index], y_train[shuffle_index]

    print("Training data:", x_train.shape, y_train.shape)
    print("Test data:", x_test.shape, y_test.shape)

    print("Start training!")
    dnn = DeepNeuralNetwork(sizes=[784, 64, 10], activation=args.activation)
    dnn.train(
        x_train, y_train, x_test, y_test,
        batch_size=args.batch_size,
        optimizer=args.optimizer,
        l_rate=args.l_rate,
        beta=args.beta
    )

if __name__ == '__main__':
    main()
