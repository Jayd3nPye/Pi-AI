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

// TEMP
// ------------------------------------------------------------------------
#include <windows.h>

// Global pointer to the image currently being displayed
static const Matrix* g_current_img = nullptr;

LRESULT CALLBACK WindowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam) {
    if (uMsg == WM_KEYDOWN && (wParam == VK_ESCAPE || wParam == VK_SPACE || wParam == VK_RETURN)) {
        DestroyWindow(hwnd); // Press Space, Enter, or Esc to move to the next image
        return 0;
    }
    if (uMsg == WM_PAINT) {
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);

        if (g_current_img) {
            const int scale = 10; // Scale 28x28 -> 280x280 pixels
            for (size_t r = 0; r < g_current_img->rows(); r++) {
                for (size_t c = 0; c < g_current_img->cols(); c++) {
                    int gray = static_cast<int>((*g_current_img)(r, c) * 255.0);
                    HBRUSH brush = CreateSolidBrush(RGB(gray, gray, gray));
                    RECT rect = {
                        static_cast<LONG>(c * scale),
                        static_cast<LONG>(r * scale),
                        static_cast<LONG>((c + 1) * scale),
                        static_cast<LONG>((r + 1) * scale)
                    };
                    FillRect(hdc, &rect, brush);
                    DeleteObject(brush);
                }
            }
        }
        EndPaint(hwnd, &ps);
        return 0;
    }
    if (uMsg == WM_DESTROY) {
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcA(hwnd, uMsg, wParam, lParam);
}

void show_image_window(const Matrix& img_28x28, size_t predicted, int expected) {
    static bool registered = false;
    const char* CLASS_NAME = "MnistViewerWindow";

    if (!registered) {
        WNDCLASSA wc = {};
        wc.lpfnWndProc = WindowProc;
        wc.hInstance = GetModuleHandleA(NULL);
        wc.lpszClassName = CLASS_NAME;
        wc.hCursor = LoadCursorA(NULL, IDC_ARROW);
        RegisterClassA(&wc);
        registered = true;
    }

    g_current_img = &img_28x28;

    std::string title = "Pred: " + std::to_string(predicted) +
                        " | Actual: " + std::to_string(expected) +
                        " (Press Space or Close)";

    RECT wr = {0, 0, 280, 280};
    AdjustWindowRect(&wr, WS_OVERLAPPEDWINDOW, FALSE);

    HWND hwnd = CreateWindowExA(
        0, CLASS_NAME, title.c_str(),
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT,
        wr.right - wr.left, wr.bottom - wr.top,
        NULL, NULL, GetModuleHandleA(NULL), NULL
    );

    MSG msg = {};
    while (GetMessageA(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }

    g_current_img = nullptr;
}
// ------------------------------------------------------------------------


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
        NeuralNetwork mnist_nn(784, {16, 10}, 1.5);
        // std::cout << "[DEBUG] Reached Checkpoint 1" << std::endl;
        std::vector<MnistData> mnist_test_data = read_mnist("../data/mini-mnist/mnist_test_10.csv");
        
        // std::cout << "[DEBUG] Reached Checkpoint 2" << std::endl;
        std::cout << "--- Predictions BEFORE Training ---\n";
        for (size_t i = 0; i < mnist_test_data.size(); i++) {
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
    } catch (const std::exception& e) {
        std::cerr << "\n[CRASH CAUGHT] Exception message: " << e.what() << std::endl;
    }

    return 0;
}