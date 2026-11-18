// IMPLEMENTATION FILE - For neural_network.h
#include "neural_network.h"

// -----------------------------------
// Member function: needs class prefix
// -----------------------------------

// -----------------
// Private Functions
// -----------------



// ----------------
// Public Functions
// ----------------

// Constructor 1 - Default neurons in each layer
NeuralNetwork::NeuralNetwork(size_t num_inputs, size_t num_outputs = 1, size_t num_hidden_layers = 1, size_t num_neurons = 2)
    : m_input_layer(num_inputs, 1)
{
    m_activation_layers.reserve(num_hidden_layers + 1);

    for (size_t i=0; i < num_hidden_layers; i++) {
        if (i == 0) {
            m_activation_layers.push_back(Layer(num_inputs, num_neurons));
        } else {
            // # Inputs = # Output Neurons
            m_activation_layers.push_back(Layer(num_neurons, num_neurons));
        }
    }

    m_activation_layers.push_back(Layer(num_neurons, num_outputs));
}

// Constructor 2 - Specified neurons in each layer inc output
NeuralNetwork::NeuralNetwork(size_t num_inputs, std::vector<size_t> layer_neurons) 
    : m_input_layer(num_inputs, 1)
{
    m_activation_layers.reserve(Layer_neurons.size());

    for (size_t i=0; i < layer_neurons.size(); i++) {
        if (i == 0) {
            m_activation_layers.push_back(Layer(num_inputs, layer_neurons[0]));
        } else {
            m_activation_layers.push_back(Layer(layer_neurons[i-1], layer_neurons[i]));
        }
    }
}


// ----------------------------------------------------------
// Friend function: NOT a member function, so no class prefix
// ----------------------------------------------------------
