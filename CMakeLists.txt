cmake_minimum_required(VERSION 3.28)
project(PiAI LANGUAGES CXX)

# SFML 3 requires at least C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Build SFML statically into our .exe
set(BUILD_SHARED_LIBS OFF)

include(FetchContent)
FetchContent_Declare(
    SFML
    GIT_REPOSITORY https://github.com/SFML/SFML.git
    GIT_TAG 3.1.0
    GIT_SHALLOW ON
)
FetchContent_MakeAvailable(SFML)

add_executable(mnist
    src/mnist.cpp
    src/matrix.cpp
    src/activation.cpp
    src/layer.cpp
    src/neural_network.cpp
)

target_include_directories(mnist PRIVATE src)

# Note: In SFML 3, the target is SFML::Graphics (instead of sfml-graphics)
target_link_libraries(mnist PRIVATE SFML::Graphics)
target_link_options(mnist PRIVATE -static)