#include "matrix.h"
#include "activation.h"
#include "layer.h"
#include "neural_network.h"
#include <iostream>
#include <vector>

int main() {
    // Basic Functions
    // Matrix matrix_one(3,3,0);
    // Matrix matrix_two(3,3,1);
    // Matrix matrix_three(3,3,2);

    // Matrix result_add = matrix_two + matrix_three;
    // matrix_one(0, 0) = 1;
    // matrix_one(1, 1) = 1;
    // matrix_one(2, 2) = 1;
    
    // std::cout << "Addition: " << result_add << "\n";
    // std::cout << "Mutable: " << matrix_one << "\n";
    // std::cout << "Subtraction: " << matrix_one - matrix_three << "\n";

    // Matrix Multiplication
    // Matrix matrix_2x3(2,3,0);
    // matrix_2x3(0, 0) = 1;
    // matrix_2x3(0, 1) = 2;
    // matrix_2x3(0, 2) = 3;
    // matrix_2x3(1, 0) = 4;
    // matrix_2x3(1, 1) = 5;
    // matrix_2x3(1, 2) = 6;

    // Matrix matrix_3x1(3,1,0);
    // matrix_3x1(0, 0) = 7;
    // matrix_3x1(1, 0) = 8;
    // matrix_3x1(2, 0) = 9;

    // std::cout << "Matrix Multiplication of: " << matrix_2x3 << "\n  by  \n" << matrix_3x1 << "\n";
    // std::cout << "Results in: " << matrix_2x3 * matrix_3x1 << "\n"; 


    // Matrix row_vector_1x3(1,3,1);

    // std::cout << "Matrix Multiplication of: " << matrix_3x1 << "\n  by  \n" << row_vector_1x3 << "\n";
    // std::cout << "Results in: " << matrix_3x1 * row_vector_1x3 << "\n"; 

    // std::cout << "Matrix Multiplication of: " << row_vector_1x3 << "\n  by  \n" << matrix_3x1 << "\n";
    // std::cout << "Results in: " << row_vector_1x3 * matrix_3x1 << "\n"; 


    // Matrix matrix_4x4 = {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}};
    // std::cout << "Nested Initializer Lists: " << matrix_4x4 << "\n";

    // std::cout << "Original: " << "2 times " << matrix_4x4 << "\n";
    // std::cout << "Resulting scalar Multiplication LHS: " << 2 * matrix_4x4 << "\n";
    // std::cout << "Resulting scalar Multiplication RHS: " << matrix_4x4 * 2 << "\n";


    // Matrix matrix_3x2 = {{1, 2}, {3, 4}, {5, 6}};
    // Matrix matrix_3x3 = {{1, 1, 1}, {2, 2, 2}, {3, 3, 3}};

    // std::cout << "Original: " << matrix_3x2;
    // std::cout << "Transpose: " << matrix_3x2.transpose() << "\n";

    // std::cout << "Original: " << matrix_3x3;
    // std::cout << "Transpose: " << matrix_3x3.transpose() << "\n";


    // Matrix cube_4x4 = {{1, 1, 1, 1}, {2, 2, 2, 2}, {4, 4, 4, 4}, {8, 8, 8, 8}};
    // Matrix two_cube_4x4 = {{2, 2, 2, 2}, {2, 2, 2, 2}, {2, 2, 2, 2}, {2, 2, 2, 2}};

    // std::cout << "Original: " << cube_4x4 << " Hadamard Product with " << two_cube_4x4 << "\n";
    // std::cout << "Hadamard Product: " << cube_4x4.hadamard(two_cube_4x4) << "\n";


    // Matrix det_2x2 = {{5, 6}, {8, 9}}; // Should equal -3
    // Matrix det_3x3 = {{2, 3, 4}, {5, 6, 7}, {8, 9, 1}}; // Should equal 27

    // std::cout << "Det of " << det_2x2 << " is " << det_2x2.det() << "\n";
    // std::cout << "Det of " << det_3x3 << " is " << det_3x3.det() << "\n";

    // Matrix cross1_3x1 = {{3}, {-3}, {1}};
    // Matrix cross2_3x1 = {{4}, {9}, {2}};

    // std::cout << "Cross product of: " << cross1_3x1 << "\n  by  \n" << cross2_3x1 << "\n";
    // std::cout << "Results in: " << cross1_3x1.cross(cross2_3x1) << "\n"; 

    // Matrix rand_4x4(4, 4, -1, 1);
    // Matrix rand_3x3(4, 4, -100, 100);

    // std::cout << "Random 4x4: " << rand_4x4 << "\n";

    // std::cout << "Random 3x3: " << rand_3x3 << "\n";
    // std::cout << "Sigmoid Applied: " << rand_3x3.apply(sigmoid) << "\n";


    // XOR Neural Network Check
    // 1. Define the 4 XOR inputs (2x1 column vectors)
    std::vector<Matrix> inputs = {
        {{0.0}, {0.0}},
        {{0.0}, {1.0}},
        {{1.0}, {0.0}},
        {{1.0}, {1.0}}
    };
    // 2. Define the 4 expected XOR outputs (1x1 matrices)
    std::vector<Matrix> targets = {
        {{0.0}},
        {{1.0}},
        {{1.0}},
        {{0.0}}
    };
    // 3. Create Neural Network:
    // 2 inputs, 4 hidden neurons, 1 output neuron, learning rate = 1.0
    NeuralNetwork nn(2, {4, 1}, 1.0);
    std::cout << "--- Predictions BEFORE Training ---\n";
    for (size_t i = 0; i < inputs.size(); i++) {
        Matrix pred = nn.predict(inputs[i]);
        std::cout << inputs[i](0, 0) << " XOR " << inputs[i](1, 0)
                  << " -> " << pred(0, 0) << " (Expected: " << targets[i](0, 0) << ")\n";
    }
    // 4. Train the network for 20,000 epochs
    size_t epochs = 20000;
    for (size_t epoch = 0; epoch < epochs; epoch++) {
        for (size_t i = 0; i < inputs.size(); i++) {
            nn.train(inputs[i], targets[i]);
        }
    }
    std::cout << "\n--- Predictions AFTER Training (" << epochs << " epochs) ---\n";
    for (size_t i = 0; i < inputs.size(); i++) {
        Matrix pred = nn.predict(inputs[i]);
        std::cout << inputs[i](0, 0) << " XOR " << inputs[i](1, 0)
                  << " -> " << pred(0, 0) << " (Expected: " << targets[i](0, 0) << ")\n";
    }



    return 0;
}