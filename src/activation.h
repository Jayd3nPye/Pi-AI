// DECLERATION FILE - For activation.cpp
#ifndef ACTIVATION_H
#define ACTIVATION_H

#include <cmath>
#include <algorithm>

// Maps input into an output within 0-1
double sigmoid(double z);

// Derivative of the sigmoid activation function - Ranges between 0 - 0.25
double sigmoid_prime(double z);

// Maps input into zero (if negative) or itself if positive
double ReLU(double z);

#endif