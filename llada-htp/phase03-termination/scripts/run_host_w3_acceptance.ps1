$ErrorActionPreference = 'Stop'
$env:PATH = 'D:\llada-w0\build-w0-probe\bin;' + $env:PATH

$repo = 'D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0'
$exe = 'D:\llada-w0\build-w0-probe\llada-token-probe.exe'
$model = 'D:\llada-w0\out\q6_K\iLLaDA-8B-Instruct-Q6_K-run1.gguf'
$outdir = 'D:\llada-w0\logs'
$progress = Join-Path $outdir 'w3-host-w3-acceptance-progress.txt'
$prompts = Get-Content (Join-Path $repo 'llada-htp\phase02-quality\prompts\quality-prompts.json') -Raw | ConvertFrom-Json

foreach ($id in @('math','chat','knowledge1')) {
    foreach ($mode in @('off','on')) {
        $outJson = Join-Path $outdir "w3-host-q6-s32-$mode-$id.json"
        $outLog = Join-Path $outdir "w3-host-q6-s32-$mode-$id.log"
        if (Test-Path $outJson) {
            Add-Content $progress ("{0} {1} {2} skipped-existing" -f (Get-Date -Format o), $mode, $id)
            continue
        }
        $content = (($prompts | Where-Object id -eq $id).content)
        $env:LLADA_PROBE_OUT = $outJson
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $extra = @()
        if ($mode -eq 'on') { $extra = @('--diffusion-early-stop') }
        & $exe -m $model -p $content -ngl 0 -t 16 -c 192 -b 160 -ub 160 `
            --diffusion-block-length 32 --diffusion-steps 160 --diffusion-algorithm 4 `
            --temp 0 --top-k 0 --top-p 1.0 --seed 1234 --diffusion-greedy @extra *> $outLog
        $rc = $LASTEXITCODE
        $sw.Stop()
        Add-Content $progress ("{0} {1} {2} rc={3} elapsed_s={4:N1}" -f (Get-Date -Format o), $mode, $id, $rc, $sw.Elapsed.TotalSeconds)
        if ($rc -ne 0) { throw "host W3 acceptance failed for $mode $id rc=$rc" }
    }
}
Add-Content $progress ("{0} ALL_DONE" -f (Get-Date -Format o))
