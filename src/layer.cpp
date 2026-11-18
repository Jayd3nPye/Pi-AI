// IMPLEMENTATION FILE - For layer.h
#include "layer.h"

// Helper runs before constructor is called
size_t validate_dims(size_t num_inputs, size_t num_neurons) {
    if (num_neurons <= 0 || num_inputs <= 0) {
        throw std::invalid_argument("Number of neurons and inputs must be greater than 0");
    }
    return num_neurons;
}


Layer::Layer(size_t num_inputs, size_t num_neurons)
    : m_z(validate_dims(num_inputs, num_neurons), 1),
      m_a(num_neurons, 1),
      m_weights(num_neurons, num_inputs, -0.1, 0.1),
      m_biases(num_neurons, 1, -0.1, 0.1)
{

}

// Foward Propogation using Z = W * X_{in} + B and applies sigmoid
void Layer::forward(const Matrix& input) {
    m_z = (m_weights * input + m_biases);
    m_a = m_z.apply(&sigmoid);
}

// Backward Propogation - Learning
Matrix Layer::backward(const Matrix& output_error, const Matrix& prev_layer_activations, double learning_rate) {
    // Where C is this cost function denoted by C = (1/2)* ∑j (yj - aLj)^2
    // δ = output_error ⊙ σ′(Z) Vectorized bersion of δLj= (∂C)/(∂aLj) * σ′(zLj)
    Matrix delta = output_error.hadamard(m_z.apply(&sigmoid_prime));
    
    // An equation for the error δl in terms of the error in the next layer, δl+1
    // δl=((wl+1)^T * δ^(l+1))⊙σ′(zl)    
    // Allows us to pass backward the error from the output ((wl+1)^T * δ^(l+1))
    Matrix prev_layer_error = m_weights.transpose() * delta;

    // An equation for the rate of change of the cost with respect to any bias/weight in the network
    // Ensure dw is num_neurons * num_inputs (r * c) so dimensions align in matrix subtraction
    Matrix dw = delta * prev_layer_activations.transpose(); // (∂C)/(∂w^(l)_{jk}) = (a^(l−1)_{k}) * δ^(l)_{j} = a_{in} * δ_{out}
    Matrix db = delta; // (∂C)/(∂b^(l)_{j}) = δ^(l)_{j}

    // Update weights and biases
    m_weights = m_weights - learning_rate * dw;
    m_biases = m_biases - learning_rate * db;

    return prev_layer_error;
}