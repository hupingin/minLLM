# build.ps1 —— 一键构建脚本（构建约定与参考项目 012.UIEngineDevelop 一致）
# ---------------------------------------------------------------------------
# 用法：
#   .\build.ps1              普通构建（已配置过就直接编译）
#   .\build.ps1 -Clean       先删掉 build 目录，从头配置再编译
#
# 它做的事只有两件：
#   1. 配置：cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
#            （若本机没有 mingw32-make，就交给 CMake 自己挑默认生成器）
#   2. 编译：cmake --build build
# 产物固定输出到 build\bin\ai.exe（由 CMakeLists.txt 里的 RUNTIME_OUTPUT_DIRECTORY 决定）。
# ---------------------------------------------------------------------------
param(
    # 加上 -Clean 参数就先删除 build 目录，实现"从零重新构建"
    [switch]$Clean
)

# 任何命令返回非零都会当成错误抛出，避免"编译失败但脚本还报成功"
$ErrorActionPreference = "Stop"

# 切到脚本所在目录，这样从任何位置调用它都能找到 CMakeLists.txt
Set-Location $PSScriptRoot

# 可选：彻底清理构建目录
if ($Clean) {
    Write-Host "[build] 清理旧的 build 目录 ..."
    Remove-Item -Recurse -Force .\build -ErrorAction SilentlyContinue
}

# 选择生成器：优先用 MinGW Makefiles（MSYS2/MinGW 环境），否则交给 CMake 默认
$genArgs = @()
if (Get-Command mingw32-make -ErrorAction SilentlyContinue) {
    $genArgs = @("-G", "MinGW Makefiles")          # 本机有 mingw32-make，明确指定生成器
    Write-Host "[build] 使用生成器：MinGW Makefiles"
} else {
    Write-Host "[build] 未找到 mingw32-make，使用 CMake 默认生成器"
}

# 第一步：配置（生成 build 目录下的构建系统）
Write-Host "[build] 配置： cmake -S . -B build $($genArgs -join ' ') -DCMAKE_BUILD_TYPE=Release"
cmake -S . -B build @genArgs -DCMAKE_BUILD_TYPE=Release
if (-not $?) { Write-Host "[build] 配置失败，请检查 CMake 与编译器是否安装"; exit 1 }

# 第二步：编译
Write-Host "[build] 编译： cmake --build build"
cmake --build build

# 编译失败时最常见的"假故障"是 Windows 上 ar.exe 复制临时目标文件的瞬时占用，
# 清理掉 objects.a 再重试一次即可（真编译错误重试仍会失败，不会掩盖问题）。
if (-not $?) {
    Write-Host "[build] 首次编译失败，清理中间文件后重试一次（Windows 下 ar.exe 偶发文件占用）..."
    Get-ChildItem -Recurse -Path .\build -Filter objects.a -ErrorAction SilentlyContinue | Remove-Item -Force
    cmake --build build
    if (-not $?) { Write-Host "[build] 编译失败"; exit 1 }
}

Write-Host "[build] 完成 -> $PSScriptRoot\build\bin\ai.exe"
Write-Host "[build] 试运行： .\build\bin\ai.exe info"
