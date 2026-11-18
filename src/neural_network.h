// DECLERATION FILE - For neural_network.cpp
#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include "layer.h"
#include "matrix.h"
#include "activation.h"

class NeuralNetwork {
private:
    Matrix m_input_layer
    std::vector<Layer> m_activation_layers;

public:
    // Constructor 1 - Default neurons in each layer
    NeuralNetwork(size_t num_inputs, size_t num_outputs = 1, size_t num_hidden_layers = 1, size_t num_neurons = 2);

    // Constructor 2 - Specified neurons in each layer inc output
    NeuralNetwork(size_t num_inputs, std::vector<size_t> layer_neurons);

};

#endif