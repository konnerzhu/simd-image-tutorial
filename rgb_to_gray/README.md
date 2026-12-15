# RGB 转灰度：第一个基准版本

输入为 RGB 字节交错排列，输出为 8 位灰度。使用定点近似公式 `(77*R + 150*G + 29*B + 128) >> 8`，系数近似 BT.601 灰度权重并通过 `+128` 四舍五入。该近似与精确的 `/1000` 公式可能在少数像素上相差 1。函数支持以字节为单位的输入和输出行跨度。输入输出缓冲区应互不重叠。

编译并运行（C++17）：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/rgb_gray
./build/rgb_gray input.ppm output.pgm
```

单配置生成器（如 Makefile、Ninja）生成 `build/rgb_gray`；Visual Studio 等多配置生成器生成 `build/Release/rgb_gray.exe`。

无参数时生成固定的 1920×1080 RGB 数据；也可提供 8 位二进制 P6 PPM，输出二进制 P5 PGM。计时仅覆盖转换，预热 5 次，再计算 100 次平均值，校验和用于消费结果。编译器在优化级别下可能自动向量化，因此这是基准实现，不能假定生成的机器码全是标量。实际耗时受机器、编译器和运行环境影响。

程序包含 SSSE3 实现，并在基准计时前校验其输出与标量实现一致。实际耗时受机器、编译器和运行环境影响。
