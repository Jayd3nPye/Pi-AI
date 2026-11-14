#include "matrix.h"
#include<iostream>

int main() {
    Matrix matrix_one(3,3,0);
    Matrix matrix_two(3,3,1);
    Matrix matrix_three(3,3,2);

    Matrix result_add = matrix_two + matrix_three;
    matrix_one(0, 0) = 1;
    matrix_one(1,1) = 1;
    matrix_one(2,2) = 1;
    
    std::cout << "Addition: " << result_add << "\n";
    std::cout << "Mutable: " << matrix_one << "\n";

}