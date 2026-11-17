// DECLERATION FILE - For layer.cpp
#ifndef LAYER_H
#define LAYER_H

#include "matrix.h"
#include "activation.h"

class Layer {
private:
    Matrix m_z;
    Matrix m_weights;
    Matrix m_biases;

public:
    // Constructor
    Layer(size_t num_neurons, size_t num_inputs);

    // Foward Propogation using Z = W * X_{in} + B
    Matrix forward(const Matrix& input);



};

#endif