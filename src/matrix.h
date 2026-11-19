// DECLERATION FILE - For matrix.cpp

// Prevents errors from having #include "matrix.h" multiple times
#ifndef MATRIX_H // If "MATRIX_H" not defined then
#define MATRIX_H

#include <iostream>
#include <vector>
#include <functional>
#include <stdexcept> // Required for std::invalid_argument
#include <initializer_list>
#include <cmath>
#include <random>
#include <algorithm>

class Matrix {
private:
    size_t rows_, cols_;
    std::vector<double> data_;

    // Private helper declarations: only Matrix methods (and friends)
    double multiplyRowByCol(const Matrix& other, size_t row, size_t col) const;
    Matrix submatrix(size_t remove_row, size_t remove_col) const;

public:
    // 1. Constructor - Using Member Initializer List
    Matrix(size_t rows, size_t cols, double init_val = 0.0)
        : rows_(rows), cols_(cols), data_(rows * cols, init_val) {
        if (rows <= 0 || cols <= 0) {
            throw std::invalid_argument("Matrix dimensions must be greater than 0.");
        }
    }

    // Constructor by nested initializer lists
    // e.g {{1, 0}, {0, 1}} creates the matrix [ 1, 0; 0, 1]
    Matrix(std::initializer_list<std::initializer_list<double>> init);

    // Randomizer Matrix Constructor
    Matrix(size_t rows, size_t cols, double min_val, double max_val);


    // 2. Accessors & Indexing (Short inline methods can stay in the header)
    // Mutable version: allows m(0, 1) = 5.0;
    double& operator()(size_t r, size_t c) { 
        if (r >= rows_ || c >= cols_) {
            throw std::out_of_range("Matrix index out of bounds.");
        }
        return data_[r * cols_ + c]; 
    }
    
    // Const version: allows reading from a const Matrix reference
    const double& operator()(size_t r, size_t c) const { 
        if (r >= rows_ || c >= cols_) {
            throw std::out_of_range("Matrix index out of bounds.");
        }
        return data_[r * cols_ + c]; 
    }

    size_t rows() const { return rows_; }
    size_t cols() const { return cols_; }
    size_t size() const { return rows_ * cols_;}

    // 3. Arithmetic Operator Declarations (Implemented in matrix.cpp)
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;

    // Matrix multiplication / Dot product
    Matrix operator*(const Matrix& other) const;

    // Matrix * n
    Matrix operator*(double scalar) const;

    // 4. Friend Overloads (Left-hand side is NOT a Matrix)
    friend Matrix operator*(double scalar, const Matrix& m); // n * Matrix
    friend std::ostream& operator<<(std::ostream& os, const Matrix& m); // __str__

    // 5. Named Linear Algebra & AI Helper Methods
    Matrix transpose() const;
    Matrix hadamard(const Matrix& other) const; // Element-wise multiplication (crucial for backprop!)
    Matrix cross(const Matrix& other) const;  // 3D Vector cross product (for 3x1 or 1x3 matrices)
    Matrix apply(std::function<double(double)> func) const; // Apply an activation function (like ReLU or Sigmoid) to every element

    // 6. Determinant
    double det() const;

    // 7. Maximum value index
    size_t argmax() const;

};

#endif