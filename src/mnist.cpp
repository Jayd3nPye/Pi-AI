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

// Using SFML libraries
#include <SFML/Graphics.hpp>
#include <cstdint> // For std::uint8_t (0-255 color values)



// Draw a number for the Neural Network
Matrix draw_number() {
    Matrix res(784, 1, 0);
    sf::RenderWindow window(sf::VideoMode({280, 280}), "Number Guesser");

    while (window.isOpen()) {

        // Update result matrix
        if (sf::Mouse::isButtonPressed(sf::Mouse::Button::Left)) {
            sf::Vector2i pixel_pos = sf::Mouse::getPosition(window);
            
            int c = pixel_pos.x / 10;
            int r = pixel_pos.y / 10;
            for (int dr = -1; dr < 2; dr++) {
                for (int dc = -1; dc < 2; dc++) {
                    if (r + dr >= 0 && r + dr < 28 && c + dc >= 0 && c + dc < 28) {
                        double delta_pixel = (dr == 0 ? 0 : -0.25) + (dc == 0 ? 0 : -0.25);

                        size_t idx = 28*(r + dr) + c + dc;
                        res(idx, 0) = std::max(res(idx, 0), 1.0 + delta_pixel);
                    }
                }
            }
        }

        while (const std::optional event = window.pollEvent()) {
            if (const auto* mouse_pressed = event->getIf<sf::Event::MouseButtonPressed>()) {
                if (mouse_pressed->button == sf::Mouse::Button::Right) {
                    res = 0 * res; // Set everything to 0
                    window.clear();
                }
            }
            
            // Close window with ESC Key or X button
            if (event->is<sf::Event::Closed>()) {
                window.close();
            } else if (const auto* keyPressed = event->getIf<sf::Event::KeyPressed>()) { // get key
                window.close();
                if (keyPressed->code == sf::Keyboard::Key::Escape) {
                    std::exit(0); // Quit program
                }
            }
        }
        
        window.clear();

        // Draw in result matrix
        sf::RectangleShape pixel({10.0f, 10.0f});
        for (size_t r = 0; r < 28; r++) {
            for (size_t c = 0; c < 28; c++) {
                std::uint8_t gray = static_cast<std::uint8_t>(res(28 * r + c, 0) * 255.0);
                pixel.setFillColor(sf::Color(gray, gray, gray));
                pixel.setPosition({c * 10.0f, r * 10.0f});
                window.draw(pixel);
            }
        }

        window.display();
    }

    return res;
}

// Display MNIST traingin data
void show_image_window(const Matrix& img_28x28, size_t predicted, int expected) {
    std::string title = "Predicted: " + std::to_string(predicted) + " | " + "Expected: " + std::to_string(expected);
    sf::RenderWindow window(sf::VideoMode({280, 280}), title);

    while (window.isOpen()) {
        // Close Window on key press / clicking X on Window GUI
        while (const std::optional event = window.pollEvent()) {
            if (event->is<sf::Event::Closed>()) {
                window.close();
            } else if (const auto* keyPressed = event->getIf<sf::Event::KeyPressed>()) { // get key
                window.close();
                if (keyPressed->code == sf::Keyboard::Key::Escape) {
                    std::exit(0); // Quit program
                }
            }
        }

        window.clear();

        // Draw each pixel
        sf::RectangleShape pixel({10.0f, 10.0f});
        for (size_t r=0; r < 28; r++) {
            for (size_t c=0; c < 28; c++) {
                std::uint8_t gray = static_cast<std::uint8_t>(img_28x28(r, c) * 255.0);
                pixel.setFillColor(sf::Color(gray, gray, gray));
                pixel.setPosition({c * 10.0f, r * 10.0f}); // x-axis = column, y-axis = row
                window.draw(pixel);
            }
        }

        window.display();
    }
}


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

Matrix to_image(const Matrix& vector) {
    Matrix im(28, 28);

    for (size_t r=0; r < 28; r++) {
        for (size_t c=0; c < 28; c++) {
            im(r, c) = vector(28*r + c, 0);
        }
    }

    return im;
}

int main() {
    try {
        NeuralNetwork mnist_nn(784, {64, 10}, 0.2);
        // std::cout << "[DEBUG] Reached Checkpoint 1" << std::endl;
        std::vector<MnistData> mnist_test_data = read_mnist("../data/mnist-full/mnist_test.csv");
        
        // std::cout << "[DEBUG] Reached Checkpoint 2" << std::endl;
        std::cout << "--- Predictions BEFORE Training ---\n";
        for (size_t i = 0; i < 10; i++) {
            Matrix pred = mnist_nn.predict(mnist_test_data[i].input);
            size_t predicted_digit = pred.argmax();
            int actual_digit = mnist_test_data[i].label;
            std::cout << "Test Image #" << i
                      << " | Predicted: " << predicted_digit
                      << " | Expected: " << actual_digit
                      << "\nPrediction Matrix: " << pred << std::endl;
                      
            // Convert 784x1 input to 28x28 matrix and pop open the GUI window!
            Matrix img_28x28 = to_image(mnist_test_data[i].input);
            show_image_window(img_28x28, predicted_digit, actual_digit);
        }

        // Training on same dataset 200 times
        size_t epochs = 3;

        std::vector<MnistData> mnist_data = read_mnist("../data/mnist-full/mnist_train.csv");
        for (size_t epoch=0; epoch < epochs; epoch++) {
            for (size_t i=0; i < mnist_data.size(); i++) {
                MnistData& image = mnist_data[i];
                mnist_nn.train(image.input, image.target);
            }
        }

        // Testing - Predictions after training
        std::cout << "\n--- Predictions AFTER Training (" << epochs << " epochs) ---\n";
        size_t total = mnist_test_data.size();
        size_t correct = 0;
        for (size_t i = 0; i < total; i++) {
            Matrix pred = mnist_nn.predict(mnist_test_data[i].input);
            size_t predicted_digit = pred.argmax();
            int actual_digit = mnist_test_data[i].label;
            
            correct += predicted_digit == (size_t)actual_digit ? 1 : 0;
        }
        std::cout << " # Of Predictions: " << total
                    << " Accuracy (\%) " << std::fixed << std::setprecision(2)
                    << ((double)correct / (double)total) * 100 << "\%" << std::endl;


        // Drawing Testing - Predictions after training
        std::cout << "\n--- USER Predictions AFTER Training (" << epochs << " epochs) ---\n";
        while (true) {
            Matrix res = draw_number();
            Matrix pred = mnist_nn.predict(res);
            size_t predicted_digit = pred.argmax();

            std::cout << " | Predicted: " << predicted_digit
                    << "\nPrediction Matrix: " << pred << std::endl;
        }


    } catch (const std::exception& e) {
        std::cerr << "\n[CRASH CAUGHT] Exception message: " << e.what() << std::endl;
    }

    return 0;
}