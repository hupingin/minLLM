# ============================================================================
# CMakeLists.txt —— 构建脚本（与参考项目 012.UIEngineDevelop 同一套约定）
#   生成器：MinGW Makefiles（MSYS2 gcc），也兼容 MSVC
#   标准：C11
#   用法：
#       cmake -S . -B build -G "MinGW Makefiles"
#       cmake --build build
# ============================================================================
cmake_minimum_required(VERSION 3.16)          # 最低 CMake 版本：3.16 起对 MinGW 支持稳定
project(aitrain C)                            # 项目名 aitrain，语言只有 C（不需要 C++）

set(CMAKE_C_STANDARD 11)                      # 使用 C11 标准（_Static_assert、snprintf 等都可用）
set(CMAKE_C_STANDARD_REQUIRED ON)             # 强制要求编译器支持 C11，不支持则报错而非降级
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)  # 可执行文件统一输出到 build/bin

# 全部源文件清单：按"底层 -> 上层"的顺序排列，便于阅读
set(AI_SOURCES
    src/util.c                                # 工具层：内存、随机数、计时、文件读取
    src/data.c                                # 数据层：递归扫描目录、拼接语料
    src/token.c                               # 分词层：字节 -> token id 词表
    src/model.c                               # 模型层：架构分派、前向/反向总入口、Adam、存盘
    src/tf.c                                  # 模型层：单块 Transformer 的前向与反向（注意力机制）
    src/train.c                               # 训练层：训练循环、采样生成、评估、梯度校验
    src/main.c                                # 入口层：命令行解析与子命令分发
)

add_executable(ai ${AI_SOURCES})              # 生成可执行文件 ai.exe
target_include_directories(ai PRIVATE src)    # 头文件搜索路径：src（于是写 #include "ai.h" 即可）

if(MSVC)
    # MSVC 分支：/utf-8 保证源码里的中文注释按 UTF-8 解析，避免乱码告警
    target_compile_options(ai PRIVATE /W3 /utf-8)
    # MSVC 自带数学函数实现，不需要单独链接 libm
else()
    # MinGW/GCC 分支：打开常用告警，但忽略"未使用参数"（接口统一时难免出现）
    target_compile_options(ai PRIVATE -Wall -Wextra -Wno-unused-parameter)
    # 定义 _CRT_SECURE_NO_WARNINGS：允许在 Windows CRT 上直接使用 fopen/strncpy 等经典函数
    target_compile_definitions(ai PRIVATE _CRT_SECURE_NO_WARNINGS)
    # 显式链接数学库 libm：expf/logf/tanhf/powf 都在里面
    target_link_libraries(ai PRIVATE m)
endif()
