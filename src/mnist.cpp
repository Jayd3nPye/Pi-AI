#include "matrix.h"
#include "activation.h"
#include "layer.h"
#include "neural_network.h"
#include <iostream>
#include <vector>

// Required for reading the csv dataset
#include <string>
#include <sstream>
#include <fstream>

struct MnistData {
    int label;
    Matrix input; // 784 x 1 Matrix of normalized pixels (pixel / 255.0)
    Matrix target; // 10 x 1 Matrix 0 for all but the actual target
};

std::vector<MnistData> read_mnist(const std::string& filename) {
    std::ifstream file(filename); // Opens the file

    if (!file.is_open()) {
        throw std::invalid_argument("Filename is invalid.");
    }

    std::vector<MnistData> res;
    // For all lines in csv dataset
    std::string line;
    while (std::getline(file, line)) {
        std::stringstream ss(line); // Turns the string into a stream to read from
        std::string token;

        std::getline(ss, token, ',');
        int label = std::stoi(token); // First token of line is the label of the image (0 - 9)
        Matrix target_vector(10, 1);
        target_vector(label, 0) = 1.0;

        Matrix input_vector(784, 1);
        int r = 0;
        while (std::getline(ss, token, ',')) {
            double val = std::stod(token); // Convert token to double
            input_vector(r, 0) = val / 255.0;
            r++;
        }

        MnistData img = {label, input_vector, target_vector};
        res.push_back(img);
    }

    return res;
}

int main() {
    try {
        NeuralNetwork mnist_nn(784, {16, 10}, 1.5);
        // std::cout << "[DEBUG] Reached Checkpoint 1" << std::endl;
        std::vector<MnistData> mnist_test_data = read_mnist("../data/mini-mnist/mnist_test_10.csv");
        
        // std::cout << "[DEBUG] Reached Checkpoint 2" << std::endl;
        std::cout << "--- Predictions BEFORE Training ---\n";
        for (size_t i = 0; i < mnist_test_data.size(); i++) {
            Matrix pred = mnist_nn.predict(mnist_test_data[i].input);
            std::cout << "Input Data: " << mnist_test_data[i].input << "\n"
                    << "-> Prediction: " << pred << " Predicted Value: " << pred.argmax() << "\n"
                    << "-> Expected: " << mnist_test_data[i].target << "Expected Value: " 
                    << mnist_test_data[i].label << std::endl;
        }

        // Training
        size_t epochs = 10;

        std::vector<MnistData> mnist_data = read_mnist("../data/mini-mnist/mnist_train_100.csv");
        for (size_t epoch=0; epoch < epochs; epoch++) {
            for (size_t i=0; i < mnist_data.size(); i++) {
                MnistData& image = mnist_data[i];
                mnist_nn.train(image.input, image.target);
            }
        }

        // Testing - Predictions after training
        std::cout << "\n--- Predictions AFTER Training (" << epochs << " epochs) ---\n";
        for (size_t i = 0; i < mnist_test_data.size(); i++) {
            Matrix pred = mnist_nn.predict(mnist_test_data[i].input);
            std::cout << "Input Data: " << mnist_test_data[i].input << "\n"
                    << "-> Prediction: " << pred << " Predicted Value: " << pred.argmax() << "\n"
                    << "-> Expected: " << mnist_test_data[i].target << "Expected Value: " 
                    << mnist_test_data[i].label << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "\n[CRASH CAUGHT] Exception message: " << e.what() << std::endl;
    }

    return 0;
}