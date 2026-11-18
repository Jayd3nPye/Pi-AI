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
NeuralNetwork::NeuralNetwork(size_t num_inputs, size_t num_outputs, size_t num_hidden_layers, size_t num_neurons, double learning_rate)
    : m_input_layer(num_inputs, 1),
      m_learning_rate(learning_rate)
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
NeuralNetwork::NeuralNetwork(size_t num_inputs, std::vector<size_t> layer_neurons, double learning_rate)
    : m_input_layer(num_inputs, 1),
      m_learning_rate(learning_rate)
{
    m_activation_layers.reserve(layer_neurons.size());

    for (size_t i=0; i < layer_neurons.size(); i++) {
        if (i == 0) {
            m_activation_layers.push_back(Layer(num_inputs, layer_neurons[0]));
        } else {
            m_activation_layers.push_back(Layer(layer_neurons[i-1], layer_neurons[i]));
        }
    }
}

// Predict based on a given input
Matrix NeuralNetwork::predict(const Matrix& input_data) {
    if (input_data.cols() != m_input_layer.cols() || input_data.rows() != m_input_layer.rows()) {
        throw std::invalid_argument("Input data is of invalid form.");
    }

    // Read in the data to input_layer
    m_input_layer = input_data;

    for (size_t l=0; l < m_activation_layers.size(); l++) {
        if (l == 0) {
            m_activation_layers[l].forward(m_input_layer);
        } else {
            m_activation_layers[l].forward(m_activation_layers[l-1].activation_values());
        }
    }

    return m_activation_layers.back().activation_values();
}


// Training - Takes Input & Expected Output
void NeuralNetwork::train(const Matrix& input_data, const Matrix& target) {
    // What the Neural Network believes the output is
    Matrix prediction = predict(input_data);

    // Output layer error relative to actual output (target)
    Matrix error = prediction - target;

    size_t l = m_activation_layers.size() - 1; // Number of layers exc. Input layer
    bool more_layers = true;

    while (more_layers) {
        if (l == 0) {
            error = m_activation_layers[l].backward(error, m_input_layer, m_learning_rate);
            more_layers = false;
        } else {
            error = m_activation_layers[l].backward(error, m_activation_layers[l-1].activation_values(), m_learning_rate);
            l--;
        }
    }

}

// ----------------------------------------------------------
// Friend function: NOT a member function, so no class prefix
// ----------------------------------------------------------
