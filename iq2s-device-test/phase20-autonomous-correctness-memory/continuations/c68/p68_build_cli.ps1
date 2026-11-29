# Phase 68 - build a llama-cli set that matches the current standard libraries.
#
# cli63 on the device is a mismatched mixture: its hexagon is 2edec255, its skel
# is 312ad7b7, and its libggml-cpu.so is 1599cd0a, which predates the dotprod fix.
# llama-cli with that set hangs in "Loading model..." for over 900 s, so it is not
# usable for the practical check.
#
# This builds from the current tree with the same recipe as the standard libs
# (hexagon on, dotprod on) so the whole set is consistent, and asserts dotprod the
# way Phase 64 requires.
param(
    [string]$Dir  = 'build/c68-cli',
    [string]$Arch = 'armv8.6-a+dotprod+i8mm'
)

$ErrorActionPreference = 'Stop'
Set-Location 'D:\ghq\github.com\yuubinnkyoku\llama.cpp-c51'

$sdk       = 'C:/Qualcomm/Hexagon_SDK/6.6.0.0'
$cmake     = "$sdk/tools/cmake-3.28.3-windows-x86_64/bin/cmake.exe"
$tools     = "$sdk/tools/HEXAGON_Tools/19.0.07"
$toolchain = 'D:/android-sdk/ndk/29.0.14206865/build/cmake/android.toolchain.cmake'
$ninja     = (Get-Command ninja).Source

if (-not (Test-Path $cmake)) { throw "SDK cmake missing: $cmake" }

& $cmake -B $Dir -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" "-DCMAKE_TOOLCHAIN_FILE=$toolchain" `
    '-DANDROID_ABI=arm64-v8a' '-DANDROID_PLATFORM=android-28' '-DCMAKE_BUILD_TYPE=Release' `
    '-DBUILD_SHARED_LIBS=ON' '-DGGML_NATIVE=OFF' '-DGGML_OPENMP=OFF' '-DGGML_CPU_REPACK=ON' `
    '-DGGML_HEXAGON=ON' "-DHEXAGON_SDK_ROOT=$sdk" "-DHEXAGON_TOOLS_ROOT=$tools" `
    '-DPREBUILT_LIB_DIR=toolv19_v81' "-DGGML_CPU_ARM_ARCH=$Arch" `
    '-DGGML_BUILD_EXAMPLES=OFF' '-DGGML_BUILD_TESTS=OFF'
if ($LASTEXITCODE -ne 0) { throw 'configure failed' }

& $cmake --build $Dir --target llama-cli -- -j 16
if ($LASTEXITCODE -ne 0) { throw 'build failed' }

$cache = (Get-Content "$Dir/CMakeCache.txt" | Where-Object { $_ -match '^GGML_CPU_ARM_ARCH:' })
Write-Host "=== cache: $cache"
if ($cache -notmatch 'dotprod') { throw "arch flag did not take: $cache" }

$objdump = 'D:\android-sdk\ndk\29.0.14206865\toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-objdump.exe'
$cpu = "$Dir/bin/libggml-cpu.so"
if (Test-Path $cpu) {
    $sdot = (& $objdump -d --no-show-raw-insn $cpu 2>$null | Select-String -Pattern '\bsdot\b' | Measure-Object).Count
    Write-Host "=== sdot: $sdot"
    if ($sdot -eq 0) { throw 'no sdot: dotprod missing' }
}

Write-Host '=== artifacts'
Get-ChildItem "$Dir/bin" -Filter '*.so' | ForEach-Object { "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.Name }
Get-ChildItem "$Dir/bin" -Filter 'llama-cli*' | ForEach-Object { "{0}  {1}  {2}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.Length, $_.Name }
$htp = Get-ChildItem "$Dir" -Recurse -Filter 'libggml-htp-v81.so' | Select-Object -First 1
if ($htp) { Write-Host ("=== skel {0} {1}" -f (Get-FileHash $htp.FullName -Algorithm SHA256).Hash.ToLower(), $htp.Length) }
