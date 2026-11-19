// IMPLEMENTATION FILE - For matrix.h
#include "matrix.h"

// -----------------------------------
// Member function: needs class prefix
// -----------------------------------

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

Matrix Matrix::submatrix(size_t remove_row, size_t remove_col) const {
    if (rows_ <= 1 || cols_ <= 1) {
        throw std::invalid_argument("Matrix must be at least 2x2 to form a submatrix.");
    }
    if (remove_row >= rows_ || remove_col >= cols_) {
        throw std::out_of_range("Row or column to remove is out of bounds.");
    }

    Matrix submatrix(rows()-1, cols()-1);
    size_t dest_row, dest_col;

    dest_row = 0;
    for (size_t i=0; i < rows(); i++) {
        if (i == remove_row) {
            continue; // Skip Row
        }
        
        dest_col = 0;
        for (size_t j=0; j < cols(); j++) {
            if (j == remove_col) {
                continue; // Skip Col
            }

            submatrix(dest_row, dest_col) = (*this)(i, j);
            dest_col++;

        }

        dest_row++;
    }

    return submatrix;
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

// Randomizer Matrix Constructor
Matrix::Matrix(size_t rows, size_t cols, double min_val, double max_val) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("Matrix dimensions must be greater than 0.");
    }
    
    if (min_val >= max_val) {
        throw std::invalid_argument("Min value must be less than max value.");
    }

    rows_ = rows;
    cols_ = cols;

    // Reserves space for rows_ * cols_ doubles by pre-allocating the memory
    data_.reserve(rows_ * cols_);
    
    std::random_device rd; // Will be used to obtain a seed for the random number engine
    std::mt19937 gen(rd()); // Standard mersenne_twister_engine seeded with rd()
    std::uniform_real_distribution dis(min_val, max_val);

    for (size_t i=0; i < size(); i++) {
        data_.push_back(dis(gen));
    }

}


// Matrix addition
Matrix Matrix::operator+(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::invalid_argument("Matrix dimensions must match for addition.");
    }

    Matrix result(rows_, cols_);

    size_t n = size();
    for (size_t idx=0; idx < n; idx++) {
        result.data_[idx] = data_[idx] + other.data_[idx];
    }

    return result;
}

// Matrix subtraction
Matrix Matrix::operator-(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::invalid_argument("Matrix dimensions must match for subtraction.");
    }

    Matrix result(rows_, cols_);

    size_t n = size();
    for (size_t idx=0; idx < n; idx++) {
        result.data_[idx] = data_[idx] - other.data_[idx];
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

// Scalar Multiplication: Matrix * n
Matrix Matrix::operator*(double scalar) const {
    Matrix result(rows(), cols());

    size_t n = size();
    for (size_t idx=0; idx < n; idx++) {
        result.data_[idx] = data_[idx] * scalar;
    }

    return result;
}

// Transpose
Matrix Matrix::transpose() const {
    Matrix result(cols(), rows()); // Swaps rows with cols

    for (size_t i=0; i < rows(); i++) {
        for (size_t j=0; j < cols(); j++) {
            result(j, i) = (*this)(i,j);
        }
    }

    return result;

}


// Element-wise multiplication
Matrix Matrix::hadamard(const Matrix& other) const {
    if (rows() != other.rows() || cols() != other.cols()) {
        throw std::invalid_argument("Matrix dimensions must match for hadamard product.");
    }

    Matrix result(rows_, cols_);

    size_t n = size();
    for (size_t idx=0; idx < n; idx++) {
        result.data_[idx] = data_[idx] * other.data_[idx];
    }

    return result;
}

// 3D Vector Cross Product - Both vectors must either be 3x1 or 1x3
Matrix Matrix::cross(const Matrix& other) const {
    // Check if 3 element vector
    if (size() != 3 || other.size() != 3) {
        throw std::invalid_argument("Matrices must be 3D Vectors.");
    }

    Matrix cofactor_m = {
            {0.0, data_[0], other.data_[0]}, 
            {0.0, data_[1], other.data_[1]},
            {0.0, data_[2], other.data_[2]}
        };

    Matrix result(rows_, cols_); // Preserve 3x1 or 1x3 shape
    double sign = 1.0;
    for (size_t i=0; i < 3; i++) {
        result.data_[i] = sign * cofactor_m.submatrix(i, 0).det();
        sign = -sign; // Swap between 1.0 and -1.0 each iteration
    }

    return result;
}

Matrix Matrix::apply(std::function<double(double)> func) const {
    Matrix result(rows_, cols_);

    for (size_t i=0; i < size(); i++) {
        result.data_[i] = func(data_[i]);
    }

    return result;
}


// Calculating the determinant of a matrix using cofactor expansion
double Matrix::det() const {
    double det = 0;
    if (rows() != cols()) {
        throw std::invalid_argument("Matrix must be a square matrix.");
    }

    if (rows() == 1) {
        return (*this)(0, 0); // One element matrix det is the value itself
    } else if (rows() == 2) {
        // 2x2 Matrix det of [a b; c d] = ad - bc
        return (*this)(0, 0) * (*this)(1, 1) - (*this)(0, 1) * (*this)(1, 0);
    }

    // Cofactor expand along first col
    double sign = 1.0;
    for (size_t i=0; i < rows(); i++) {
        double element = (*this)(i, 0);
        if (element != 0.0) { // change to det is 0 if element is 0
            const Matrix& reduced_matrix = (*this).submatrix(i, 0); // Removing row i and col 0
            det += sign * (*this)(i, 0) * reduced_matrix.det();
        }
        sign = -sign; // Swap between 1.0 and -1.0 each iteration
    }

    return det;
}   

size_t Matrix::argmax() const {
    if (size() == 0) {
        throw std::invalid_argument("Matrix must have values.");
    }

    size_t max_index = 0; // Assume first value is max

    for (size_t i=1; i < size(); i++) {
        if (data_[i] > data_[max_index]) {
            max_index = i;
        }
    }

    return max_index;
}


// ----------------------------------------------------------
// Friend function: NOT a member function, so no class prefix
// ----------------------------------------------------------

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

Matrix operator*(double scalar, const Matrix& m) {
    return m * scalar; // scalar * m = m * scalar so just use member method
}