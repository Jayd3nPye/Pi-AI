// IMPLEMENTATION FILE - For matrix.h
#include "matrix.h"

// --------------------------------------
// Member function: needs Matrix:: prefix
// --------------------------------------

// -----------------
// Private Functions
// -----------------

double Matrix::multiplyRowByCol(const Matrix& other, size_t row, size_t col) const {
    double sum = 0.0;

    // Dot product given a 1-by-cols_ and cols_-by-1 vectors
    for (size_t k=0; k < cols_; k++) {
        double element_this = (*this)(row, k);
        double element_other = other(k, col);

        sum += element_this * element_other;
    }

    return sum;
}


// ----------------
// Public Functions
// ----------------

// Constructor by nested initializer lists
Matrix::Matrix(std::initializer_list<std::initializer_list<double>> init) {
    if (init.size() <= 0 || init.begin()->size() <= 0) {
        throw std::invalid_argument("Matrix dimensions must be greater than 0.");
    }

    rows_ = init.size();
    cols_ = init.begin()->size();

    // Reserves space for rows_ * cols_ doubles by pre-allocating the memory
    data_.reserve(rows_ * cols_);

    for (const std::initializer_list<double>& row : init) {
        if (row.size() != cols_) {
            throw std::invalid_argument("All rows must have the same number of columns");
        }

        for (double val : row) {
            data_.push_back(val);
        }
    }
}

// Matrix addition
Matrix Matrix::operator+(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::invalid_argument("Matrix dimensions must match for addition.");
    }

    Matrix result(rows_, cols_);

    for (size_t i=0; i < rows_; i++) {
        for (size_t j=0; j < cols_; j++) {
            result(i, j) = (*this)(i,j) + other(i,j);
        }
    }

    return result;
}

// Matrix subtraction
Matrix Matrix::operator-(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::invalid_argument("Matrix dimensions must match for subtraction.");
    }

    Matrix result(rows_, cols_);

    for (size_t i=0; i < rows_; i++) {
        for (size_t j=0; j < cols_; j++) {
            result(i, j) = (*this)(i,j) - other(i,j);
        }
    }

    return result;
}

// Matrix multiplication / Dot product
Matrix Matrix::operator*(const Matrix& other) const {
    // Given two matrices: r1-by-c1 and r2-by-c2
    // Multiplying together gives a matrix of r1-by-c2 (The outer dimensions r1, c2)
    // However we can only do this iff c1 == r2 (The inner dimensions c1, r2 must match)
    if (cols_ != other.rows_) {
        throw std::invalid_argument("Matrix inner dimensions must match for Matrix multiplication.");
    }

    Matrix result(rows_, other.cols_);

    for (size_t i=0; i < rows_; i++) { // Row of this matrix
        for (size_t j=0; j < other.cols_; j++) { // Col of other matrix
            result(i, j) = multiplyRowByCol(other, i, j);
        }
    }

    return result;
}

// -------------------------------------------------------------
// Friend function: NOT a member function, so no Matrix:: prefix
// -------------------------------------------------------------

std::ostream& operator<<(std::ostream& os, const Matrix& m) {
    os << "\n[ ";
    for (size_t i=0; i < m.rows_; i++) {
        if (i > 0) {
            os << "  ";
        }
        for (size_t j=0; j < m.cols_-1; j++) {
            os << m(i,j) << ", ";
        }
        if (i != m.rows_-1) {
            os << m(i, m.cols_ - 1) << ";\n";
        } else {
            os << m(i, m.cols_ - 1) << ";";
        }
    }
    os << " ]\n";

    return os;
}