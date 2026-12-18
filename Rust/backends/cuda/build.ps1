param([Parameter(Mandatory)][string]$TensorRT, [switch]$PreparationTools, [switch]$BundleRuntime)
$ErrorActionPreference = 'Stop'
if (!$env:CUDA_PATH) { throw 'Set CUDA_PATH to the CUDA Toolkit directory' }
$trt = (Resolve-Path -LiteralPath $TensorRT).Path
$cuda = $env:CUDA_PATH
$required = @("$trt/include/NvInferRuntime.h", "$trt/lib/nvinfer_10.lib",
    "$cuda/include/cuda_runtime_api.h", "$cuda/lib/x64/cudart.lib")
if ($PreparationTools) {
    $required += @("$trt/include/NvInfer.h", "$trt/include/NvOnnxParser.h", "$trt/lib/nvonnxparser_10.lib")
}
if ($BundleRuntime) {
    $runtimeDlls = @("$trt/lib/nvinfer_10.dll", "$cuda/bin/cudart64_12.dll",
        "$cuda/bin/cublas64_12.dll", "$cuda/bin/cublasLt64_12.dll", "$cuda/bin/nvrtc64_120_0.dll")
    $builtins = @(Get-ChildItem -LiteralPath "$cuda/bin" -Filter 'nvrtc-builtins64_*.dll' -File)
    if (!$builtins) { throw 'Missing CUDA NVRTC builtins DLL' }
    $runtimeDlls += $builtins.FullName
    if ($PreparationTools) {
        $runtimeDlls += @("$trt/lib/nvinfer_builder_resource_10.dll", "$trt/lib/nvonnxparser_10.dll")
    }
    $runtimeDlls += (Get-ChildItem -LiteralPath "$trt/lib" -Filter 'nvinfer*.dll' -File).FullName
    $runtimeDlls += (Get-ChildItem -LiteralPath "$cuda/bin" -Filter 'nvJitLink*.dll' -File).FullName
    $required += $runtimeDlls
}
foreach ($file in $required) {
    if (!(Test-Path -LiteralPath $file)) { throw "Missing $file" }
}
$out = Join-Path $PSScriptRoot runtime
New-Item -ItemType Directory -Force -Path $out | Out-Null
$flags = @('/nologo', '/EHsc', '/std:c++17', '/O2', '/MD', "/I$trt/include", "/I$cuda/include")
$libs = @("/LIBPATH:$trt/lib", "/LIBPATH:$cuda/lib/x64", 'nvinfer_10.lib', 'cudart.lib')
& cl.exe @flags /LD "/Fo$out/adapter.obj" "/Fe$out/speech_cuda_adapter.dll" "$PSScriptRoot/adapter.cpp" /link @libs "/IMPLIB:$out/speech_cuda_adapter.lib"
if ($LASTEXITCODE) { throw "MSVC failed ($LASTEXITCODE)" }
if ($PreparationTools) {
    & cl.exe @flags "/Fo$out/prepare.obj" "/Fe$out/speech-cuda-prepare.exe" "$PSScriptRoot/prepare.cpp" /link @libs nvonnxparser_10.lib
    if ($LASTEXITCODE) { throw "MSVC failed ($LASTEXITCODE)" }
}
if ($BundleRuntime) {
    Copy-Item -LiteralPath ($runtimeDlls | Sort-Object -Unique) -Destination $out
}
