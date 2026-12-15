# 图像 SIMD 优化（一）：从交错 RGB 到并行灰度计算

RGB 图像的每个像素由红、绿、蓝三个分量组成。转换为灰度时，本示例使用接近 BT.601 权重的定点公式：

```cpp
gray = (77 * R + 150 * G + 29 * B + 128) >> 8;
```

系数之和为 256，右移 8 位相当于除以 256；加 128 实现四舍五入。它近似 `0.299*R + 0.587*G + 0.114*B`，少数像素的结果可能相差 1。标量和 SIMD 版本使用相同的定点公式。

## 1. 标量实现和数据布局

RGB24 图像每个通道占一个字节，每个像素占三个字节。内存中的像素交错排列：

```text
像素：    0           1           2           3
字节：  R0 G0 B0    R1 G1 B1    R2 G2 B2    R3 G3 B3
```

标量实现依次读取三个字节，计算一个灰度值：

```cpp
for (size_t x = 0; x < width; ++x) {
    dst[x] = static_cast<uint8_t>(
        (77 * src[3*x] + 150 * src[3*x+1]
         + 29 * src[3*x+2] + 128) >> 8);
}
```

SIMD 可以用一条指令对多个数据执行同一种操作。为了同时计算多个像素，我们先将交错数据整理为三个向量：

```text
R： R0 R1 R2 R3 ...
G： G0 G1 G2 G3 ...
B： B0 B1 B2 B3 ...
```

这样，每个向量中相同位置的 R、G、B 属于同一个像素，可以分别乘以对应系数，再相加。

## 2. 为什么要加载三次？

本例使用 128 位寄存器，每个寄存器容纳 16 个字节。16 个 RGB24 像素恰好占 48 字节，也就是三个寄存器：

```cpp
__m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
__m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
__m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32));
```

`_mm_loadu_si128` 允许地址没有按 16 字节对齐。三次加载后的数据跨越像素边界：

```text
a: R0  G0  B0  R1  G1  B1  ... R5
b: G5  B5  R6  G6  B6  R7  ... G10
c: B10 R11 G11 B11 R12 ...      B15
```

每个像素是 3 字节，加载宽度是 16 字节，两者不能整除，所以需要从三个寄存器中分别提取并合并通道。循环只在当前行至少剩余 16 个像素时执行这三次加载，不会为了填满寄存器越过这些像素。

## 3. 用 shuffle 拆分 RGB 通道

SSSE3 的 `_mm_shuffle_epi8` 根据掩码选择输入字节并重新排列。如果掩码字节的最高位为 1，对应输出字节置零。本例用 `-1` 表示该位置。

例如，第一个加载块里的 R 字节位于索引 `0、3、6、9、12、15`：

```cpp
const __m128i mask = _mm_setr_epi8(
    0, 3, 6, 9, 12, 15,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
__m128i part = _mm_shuffle_epi8(a, mask);
```

结果为：

```text
R0 R1 R2 R3 R4 R5 0 0 0 0 0 0 0 0 0 0
```

代码对三个加载块分别使用掩码，把字节直接放到最终通道向量中的位置，再用 `_mm_or_si128` 合并：

```cpp
ch[i] = _mm_or_si128(
    _mm_or_si128(_mm_shuffle_epi8(a, mask[i][0]),
                 _mm_shuffle_epi8(b, mask[i][1])),
    _mm_shuffle_epi8(c, mask[i][2]));
```

三个掩码写入的位置互不重叠，其余位置均为零。分别对 R、G、B 操作后，`ch[0]`、`ch[1]`、`ch[2]` 各包含 16 个按像素顺序排列的通道值。

## 4. 为什么扩展到 16 位整数？

通道输入虽然是 8 位，中间结果却可能超过 255。系数之和为 256，因此最大的舍入前分子是：

```text
77×255 + 150×255 + 29×255 + 128 = 65408
```

这个值放不进 8 位，但可以放进无符号 16 位整数的范围 `0～65535`。因此，本实现用 `_mm_unpacklo_epi8` 和 `_mm_unpackhi_epi8` 将 16 个字节分别扩展为两组 16 位整数：

```cpp
const __m128i zero = _mm_setzero_si128();
__m128i r_lo = _mm_unpacklo_epi8(ch[0], zero);
__m128i r_hi = _mm_unpackhi_epi8(ch[0], zero);
```

每组有 8 个通道值。G、B 也做同样的扩展，然后用 `_mm_mullo_epi16` 分别乘以 77、150、29，并用 `_mm_add_epi16` 相加、加上 128。16 位加法保留中间结果的位模式；虽然部分值超过有符号 16 位上限，最大值仍小于 65536，因此没有丢失有效位。

```cpp
__m128i sum = _mm_add_epi16(
    _mm_add_epi16(_mm_mullo_epi16(r_lo, r_coefficient),
                  _mm_mullo_epi16(g_lo, g_coefficient)),
    _mm_add_epi16(_mm_mullo_epi16(b_lo, b_coefficient), rounding));
__m128i gray = _mm_srli_epi16(sum, 8);
```

`_mm_srli_epi16` 是逻辑右移，会在高位补零，因此按无符号位模式得到正确结果。两组结果都在 `0～255`，可以用 `_mm_packus_epi16` 打包为 16 个字节，再用 `_mm_storeu_si128` 写出。

## 5. 行尾、行跨度和 CPU 支持

每行先按 16 个像素一组处理，剩余像素使用标量公式。例如宽度为 19 时，SIMD 处理前 16 个，标量处理最后 3 个。宽度小于 16 时整行由标量处理。

`src_stride` 和 `dst_stride` 以字节为单位，分别指定输入和输出相邻行起始地址之间的距离，因此支持带行填充的图像。输入和输出缓冲区应互不重叠。

程序在运行时检查 SSSE3 支持；不支持时使用标量实现。SIMD 计时标签在回退时仍会显示 `SIMD`，因此比较时需要确认机器支持 SSSE3。

## 6. 构建、验证和测量

在本目录下使用 CMake 构建 Release 版本：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

单配置生成器（如 Ninja、Makefile）通常生成 `build/rgb_gray`；Visual Studio 等多配置生成器生成 `build/Release/rgb_gray.exe`。例如：

```sh
./build/rgb_gray
./build/rgb_gray input.ppm output.pgm
```

无参数时，程序生成固定的 1920×1080 RGB 数据；也可读取 8 位二进制 P6 PPM，并输出 P5 PGM。程序分别预热两种实现，逐字节比较结果，再测量各 100 次转换的平均耗时，打印耗时、速度比和校验和。校验和不能替代逐字节比较，因为不同输出可能具有相同校验和。

标量代码也可能被编译器自动向量化；耗时受 CPU、编译器、构建选项和输入影响。应在目标机器上运行 Release 构建，以当前代码的测量结果为准。
