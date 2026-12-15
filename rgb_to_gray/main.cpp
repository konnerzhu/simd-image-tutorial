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
#if defined(_M_X64) || defined(__x86_64__)
#include <tmmintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define RGB_X86 1
#endif

// RGB byte order, one byte per channel. Strides are measured in bytes.
void rgb_to_gray(const uint8_t* src, size_t src_stride, uint8_t* dst,
                 size_t dst_stride, size_t width, size_t height) {
    for (size_t y = 0; y < height; ++y) {
        const uint8_t* row = src + y * src_stride;
        uint8_t* out = dst + y * dst_stride;
        for (size_t x = 0; x < width; ++x) {
            out[x] = static_cast<uint8_t>((77 * row[3*x] + 150 * row[3*x+1]
                                           + 29 * row[3*x+2] + 128) >> 8);
        }
    }
}

#if defined(RGB_X86)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("ssse3")))
#endif
static void rgb_to_gray_ssse3(const uint8_t* src, size_t src_stride, uint8_t* dst,
                      size_t dst_stride, size_t width, size_t height) {
    const __m128i z = _mm_setzero_si128();
    const __m128i r_coefficient = _mm_set1_epi16(77);
    const __m128i g_coefficient = _mm_set1_epi16(150);
    const __m128i b_coefficient = _mm_set1_epi16(29);
    const __m128i rounding = _mm_set1_epi16(128);
    const __m128i mask[3][3] = {
        {_mm_setr_epi8(0,3,6,9,12,15,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1), _mm_setr_epi8(-1,-1,-1,-1,-1,-1,2,5,8,11,14,-1,-1,-1,-1,-1), _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,4,7,10,13)},
        {_mm_setr_epi8(1,4,7,10,13,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1), _mm_setr_epi8(-1,-1,-1,-1,-1,0,3,6,9,12,15,-1,-1,-1,-1,-1), _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,2,5,8,11,14)},
        {_mm_setr_epi8(2,5,8,11,14,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1), _mm_setr_epi8(-1,-1,-1,-1,-1,1,4,7,10,13,-1,-1,-1,-1,-1,-1), _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,3,6,9,12,15)}
    };
    for (size_t y = 0; y < height; ++y) {
        const uint8_t* row = src + y * src_stride;
        uint8_t* out = dst + y * dst_stride;
        size_t x = 0;
        for (; width - x >= 16; x += 16) {
            const uint8_t* p = row + 3*x;
            __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p+16));
            __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p+32));
            __m128i ch[3];
            for (int i = 0; i < 3; ++i)
                ch[i] = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(a, mask[i][0]), _mm_shuffle_epi8(b, mask[i][1])), _mm_shuffle_epi8(c, mask[i][2]));
            __m128i r_lo = _mm_unpacklo_epi8(ch[0], z), g_lo = _mm_unpacklo_epi8(ch[1], z), b_lo = _mm_unpacklo_epi8(ch[2], z);
            __m128i r_hi = _mm_unpackhi_epi8(ch[0], z), g_hi = _mm_unpackhi_epi8(ch[1], z), b_hi = _mm_unpackhi_epi8(ch[2], z);
            // The maximum rounded sum is 256 * 255 + 128, which fits in 16 bits.
            __m128i gray_lo = _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(r_lo, r_coefficient),
                                                          _mm_mullo_epi16(g_lo, g_coefficient)),
                                             _mm_add_epi16(_mm_mullo_epi16(b_lo, b_coefficient), rounding));
            __m128i gray_hi = _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(r_hi, r_coefficient),
                                                          _mm_mullo_epi16(g_hi, g_coefficient)),
                                             _mm_add_epi16(_mm_mullo_epi16(b_hi, b_coefficient), rounding));
            gray_lo = _mm_srli_epi16(gray_lo, 8);
            gray_hi = _mm_srli_epi16(gray_hi, 8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out+x), _mm_packus_epi16(gray_lo, gray_hi));
        }
        for (; x < width; ++x)
            out[x] = static_cast<uint8_t>((77 * row[3*x] + 150 * row[3*x+1] + 29 * row[3*x+2] + 128) >> 8);
    }
}
#endif

void rgb_to_gray_simd(const uint8_t* src, size_t src_stride, uint8_t* dst,
                      size_t dst_stride, size_t width, size_t height) {
#if defined(RGB_X86)
#if defined(_MSC_VER)
    int cpu[4];
    __cpuid(cpu, 1);
    if (cpu[2] & (1 << 9)) {
#else
    if (__builtin_cpu_supports("ssse3")) {
#endif
        rgb_to_gray_ssse3(src, src_stride, dst, dst_stride, width, height);
        return;
    }
#endif
    rgb_to_gray(src, src_stride, dst, dst_stride, width, height);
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
        std::vector<uint8_t> scalar(gray.size());
        for (int i = 0; i < warmup; ++i)
            rgb_to_gray(image.pixels.data(), image.width*3, gray.data(), image.width, image.width, image.height);
        for (int i = 0; i < warmup; ++i)
            rgb_to_gray_simd(image.pixels.data(), image.width*3, scalar.data(), image.width, image.width, image.height);
        if (gray != scalar) throw std::runtime_error("SIMD output differs from scalar output");
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i)
            rgb_to_gray(image.pixels.data(), image.width*3, gray.data(), image.width, image.width, image.height);
        auto end = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end-start).count() / iterations;
        start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i)
            rgb_to_gray_simd(image.pixels.data(), image.width*3, scalar.data(), image.width, image.width, image.height);
        end = std::chrono::steady_clock::now();
        double simd_ms = std::chrono::duration<double, std::milli>(end-start).count() / iterations;
        uint64_t checksum = 0;
        for (uint8_t p : gray) checksum += p;
        std::cout << image.width << "x" << image.height << ", " << iterations << " iterations\n"
                  << std::fixed << std::setprecision(3) << "Scalar: " << ms << " ms/image\n"
                  << "SIMD:   " << simd_ms << " ms/image (" << ms / simd_ms << "x speedup)\n"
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
