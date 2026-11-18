// DECLERATION FILE - For layer.cpp
#ifndef LAYER_H
#define LAYER_H

#include "matrix.h"
#include "activation.h"

class Layer {
private:
    Matrix m_z;
    Matrix m_a;
    Matrix m_weights;
    Matrix m_biases;

public:
    // Constructor - MUST MATCH neural_network.h constructor
    Layer(size_t num_inputs, size_t num_neurons);

    // Return activation_values - sigmoid(z)
    Matrix activation_values() const { return m_a; }

    // Return activation_values - Z = W * X_{in} + B 
    Matrix unactivated_sum() const { return m_z; }

    // Foward Propogation using Z = W * X_{in} + B and applies sigmoid
    void forward(const Matrix& input);

    // Backward Propogation - Learning
    Matrix backward(const Matrix& output_error, const Matrix& prev_layer_activations, double learning_rate);



};

#endif