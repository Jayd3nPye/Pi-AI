// IMPLEMENTATION FILE - For activation.h
#include "activation.h"

double sigmoid(double z) {
    return 1.0 / (1.0 + std::exp(-z));
}

double sigmoid_prime(double z) {
    double res = sigmoid(z);
    return res * (1 - res);
}

double ReLU(double z) {
    return z > 0 ? z : 0;
}

