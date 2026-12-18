param([Parameter(Mandatory)][string]$TensorRT)
$ErrorActionPreference = 'Stop'
if (!$env:CUDA_PATH) { throw 'Set CUDA_PATH to the CUDA Toolkit directory' }
$trt = (Resolve-Path -LiteralPath $TensorRT).Path
$cuda = $env:CUDA_PATH
foreach ($file in @("$trt/include/NvInfer.h", "$trt/include/NvOnnxParser.h",
    "$trt/lib/nvinfer_10.lib", "$trt/lib/nvonnxparser_10.lib",
    "$cuda/include/cuda_runtime_api.h", "$cuda/lib/x64/cudart.lib")) {
    if (!(Test-Path -LiteralPath $file)) { throw "Missing $file" }
}
$out = Join-Path $PSScriptRoot runtime
New-Item -ItemType Directory -Force -Path $out | Out-Null
& cl.exe /nologo /EHsc /std:c++17 /O2 /MD "/I$trt/include" "/I$cuda/include" "/Fo$out/worker.obj" "/Fe$out/speech-cuda.exe" "$PSScriptRoot/worker.cpp" /link "/LIBPATH:$trt/lib" "/LIBPATH:$cuda/lib/x64" nvinfer_10.lib nvonnxparser_10.lib cudart.lib
if ($LASTEXITCODE) { throw "MSVC failed ($LASTEXITCODE)" }
