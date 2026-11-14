// IMPLEMENTATION FILE - For matrix.h
#include "matrix.h"


// Member function: needs Matrix:: prefix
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

// Friend function: NOT a member function, so no Matrix:: prefix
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