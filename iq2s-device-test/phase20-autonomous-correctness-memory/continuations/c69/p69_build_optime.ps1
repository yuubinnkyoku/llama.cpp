# Phase 69 - build the per-op timing instrument.
#
# Same recipe as the standard so the only difference is the instrument. The
# statistical gates were the last two phases' lesson: dotprod must still be there,
# otherwise the instrument measures a crippled build and Phase 64 repeats itself.
param(
    [string]$Dir  = 'build/c69-op',
    [string]$Arch = 'armv8.6-a+dotprod+i8mm'
)

$ErrorActionPreference = 'Stop'
Set-Location 'D:\ghq\github.com\yuubinnkyoku\llama.cpp-c51'

$ndkRoot   = 'D:/android-sdk/ndk/29.0.14206865'
$toolchain = "$ndkRoot/build/cmake/android.toolchain.cmake"
$ninja     = (Get-Command ninja).Source

& cmake -B $Dir -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" "-DCMAKE_TOOLCHAIN_FILE=$toolchain" `
    '-DANDROID_ABI=arm64-v8a' '-DANDROID_PLATFORM=android-28' '-DCMAKE_BUILD_TYPE=Release' `
    '-DBUILD_SHARED_LIBS=ON' '-DGGML_HEXAGON=OFF' '-DGGML_OPENMP=OFF' '-DGGML_LLAMAFILE=ON' `
    '-DGGML_CPU_REPACK=ON' '-DGGML_NATIVE=OFF' '-DGGML_BUILD_EXAMPLES=OFF' '-DGGML_BUILD_TOOLS=OFF' `
    "-DGGML_CPU_ARM_ARCH=$Arch"
if ($LASTEXITCODE -ne 0) { throw 'configure failed' }

& cmake --build $Dir --target ggml-cpu -- -j 16
if ($LASTEXITCODE -ne 0) { throw 'build failed' }

$cache = (Get-Content "$Dir/CMakeCache.txt" | Where-Object { $_ -match '^GGML_CPU_ARM_ARCH:' })
Write-Host "=== cache: $cache"
if ($cache -notmatch 'dotprod') { throw "arch flag did not take: $cache" }

$objdump = "$ndkRoot/toolchains/llvm/prebuilt/windows-x86_64/bin/llvm-objdump.exe"
$f = "$Dir/bin/libggml-cpu.so"
$sdot = (& $objdump -d --no-show-raw-insn $f 2>$null | Select-String -Pattern '\bsdot\b' | Measure-Object).Count
Write-Host "=== sdot: $sdot"
if ($sdot -eq 0) { throw 'no sdot: dotprod missing' }
$nm = (& $objdump -d --no-show-raw-insn $f 2>$null | Select-String -Pattern 'ggml_cpu_op_timing' | Measure-Object).Count
Write-Host "=== timing symbol refs: $nm"

Write-Host ("=== {0}  {1}  {2}" -f (Get-FileHash $f -Algorithm SHA256).Hash.ToLower(), (Get-Item $f).Length, $f)
