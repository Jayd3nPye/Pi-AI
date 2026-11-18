// IMPLEMENTATION FILE - For layer.h
#include "layer.h"

// Helper runs before constructor is called
size_t validate_dims(size_t num_inputs, size_t num_neurons) {
    if (num_neurons <= 0 || num_inputs <= 0) {
        throw std::invalid_argument("Number of neurons and inputs must be greater than 0");
    }
    return num_neurons;
}


Layer::Layer(size_t num_neurons, size_t num_inputs)
    : m_z(validate_dims(num_neurons, num_inputs), 1),
      m_a(num_neurons, 1),
      m_weights(num_neurons, num_inputs, -0.1, 0.1),
      m_biases(num_neurons, 1, -0.1, 0.1)
{

}

// Foward Propogation using Z = W * X_{in} + B and applies sigmoid
void Layer::forward(const Matrix& input) {
    m_z = (m_weights * input + m_biases)
    m_a = m_z.apply(&sigmoid);
}

// Backward Propogation - Learning
Matrix Layer::backward(const Matrix& output_error, const Matrix& prev_layer_activations, double learning_rate) {
    
}