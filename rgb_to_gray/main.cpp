#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// RGB byte order, one byte per channel. Strides are measured in bytes.
void rgb_to_gray(const uint8_t* src, size_t src_stride, uint8_t* dst,
                 size_t dst_stride, size_t width, size_t height) {
    for (size_t y = 0; y < height; ++y) {
        const uint8_t* row = src + y * src_stride;
        uint8_t* out = dst + y * dst_stride;
        for (size_t x = 0; x < width; ++x) {
            // BT.601 coefficients, rounded to the nearest integer.
            out[x] = static_cast<uint8_t>((299 * row[3*x] + 587 * row[3*x+1]
                                           + 114 * row[3*x+2] + 500) / 1000);
        }
    }
}

struct Image { size_t width, height; std::vector<uint8_t> pixels; };

std::string token(std::istream& in) {
    std::string s;
    while (in >> s) {
        if (s[0] != '#') return s;
        in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    throw std::runtime_error("Invalid PPM header");
}

Image read_ppm(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in || token(in) != "P6") throw std::runtime_error("Expected a binary P6 PPM file");
    auto w = std::stoull(token(in));
    auto h = std::stoull(token(in));
    if (token(in) != "255" || !w || !h || w > SIZE_MAX / 3 / h)
        throw std::runtime_error("Expected valid dimensions and max value 255");
    char separator;
    if (!in.get(separator) || (separator != ' ' && separator != '\n' && separator != '\r' && separator != '\t'))
        throw std::runtime_error("Invalid PPM separator");
    if (separator == '\r' && in.peek() == '\n') in.get();
    Image image{static_cast<size_t>(w), static_cast<size_t>(h), std::vector<uint8_t>(w*h*3)};
    if (!in.read(reinterpret_cast<char*>(image.pixels.data()), image.pixels.size()))
        throw std::runtime_error("Truncated PPM image");
    return image;
}

int main(int argc, char** argv) {
    try {
        if (argc != 1 && argc != 3) {
            std::cerr << "Usage: " << argv[0] << " [input.ppm output.pgm]\n";
            return 1;
        }
        Image image = argc == 3 ? read_ppm(argv[1]) : Image{1920, 1080, std::vector<uint8_t>(1920*1080*3)};
        if (argc == 1) {
            uint32_t state = 12345;
            for (auto& p : image.pixels) { state = state * 1664525u + 1013904223u; p = static_cast<uint8_t>(state >> 24); }
        }
        std::vector<uint8_t> gray(image.width * image.height);
        constexpr int warmup = 5, iterations = 100;
        for (int i = 0; i < warmup; ++i)
            rgb_to_gray(image.pixels.data(), image.width*3, gray.data(), image.width, image.width, image.height);
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i)
            rgb_to_gray(image.pixels.data(), image.width*3, gray.data(), image.width, image.width, image.height);
        auto end = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end-start).count() / iterations;
        uint64_t checksum = 0;
        for (uint8_t p : gray) checksum += p;
        std::cout << image.width << "x" << image.height << ", " << iterations << " iterations\n"
                  << std::fixed << std::setprecision(3) << "Average: " << ms << " ms/image\n"
                  << "Checksum: " << checksum << '\n';
        if (argc == 3) {
            std::ofstream out(argv[2], std::ios::binary);
            out << "P5\n" << image.width << ' ' << image.height << "\n255\n";
            out.write(reinterpret_cast<const char*>(gray.data()), gray.size());
            if (!out) throw std::runtime_error("Failed to write output image");
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
