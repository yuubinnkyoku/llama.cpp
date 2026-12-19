$ErrorActionPreference = 'Stop'
$env:PATH = 'D:\llada-w0\build-w0-probe\bin;' + $env:PATH

$repo = 'D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0'
$exe = 'D:\llada-w0\build-w0-probe\llada-token-probe.exe'
$model = 'D:\llada-w0\out\iLLaDA-8B-Instruct-BF16-run1.gguf'
$outdir = 'D:\llada-w0\logs'
$progress = Join-Path $outdir 'w2-host-bf16-progress.txt'
$ids = @('math','code','chat','math2','explain1','dialogue2','code2','knowledge1')

# Use the W2 prompt set (it contains the three W0 prompts unchanged).
$prompts = Get-Content (Join-Path $repo 'llada-htp\phase02-quality\prompts\quality-prompts.json') -Raw | ConvertFrom-Json

foreach ($id in $ids) {
    $outJson = Join-Path $outdir "w2-host-bf16-s32-$id.json"
    $outLog = Join-Path $outdir "w2-host-bf16-s32-$id.log"
    if (Test-Path $outJson) {
        Add-Content $progress ("{0} {1} skipped-existing" -f (Get-Date -Format o), $id)
        continue
    }
    $content = (($prompts | Where-Object id -eq $id).content)
    $env:LLADA_PROBE_OUT = $outJson
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $exe -m $model -p $content -ngl 0 -t 16 -c 128 -b 96 -ub 96 `
        --diffusion-block-length 32 --diffusion-steps 96 --diffusion-algorithm 4 `
        --temp 0 --top-k 0 --top-p 1.0 --seed 1234 --diffusion-greedy *> $outLog
    $rc = $LASTEXITCODE
    $sw.Stop()
    Add-Content $progress ("{0} {1} rc={2} elapsed_s={3:N1}" -f (Get-Date -Format o), $id, $rc, $sw.Elapsed.TotalSeconds)
    if ($rc -ne 0) { throw "host BF16 reference failed for $id rc=$rc" }
}
Add-Content $progress ("{0} ALL_DONE" -f (Get-Date -Format o))
