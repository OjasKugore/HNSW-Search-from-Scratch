param(
    [string]$Demo = ".\hnsw_demo.exe"
)

$ErrorActionPreference = "Stop"

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("hnsw-cli-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null

function Invoke-Demo {
    param(
        [string[]]$Arguments,
        [string]$StdinText = $null
    )
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if ($null -ne $StdinText) {
            $output = $StdinText | & $Demo @Arguments 2>&1
        } else {
            $output = & $Demo @Arguments 2>&1
        }
        $code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $prev
    }
    return @{
        ExitCode = $code
        Output   = ($output | Out-String)
    }
}

try {
    $wordsPath = Join-Path $tmp "words"
    $numbersPath = Join-Path $tmp "numbers"
    $badPath = Join-Path $tmp "bad"
    $indexPath = Join-Path $tmp "index"
    $originalPath = Join-Path $tmp "original"

    Set-Content -Path $wordsPath -Value @(
        "king 1 0",
        "queen 0.9 0.1",
        "1 0 1",
        "opposite -1 0"
    ) -Encoding Ascii

    Set-Content -Path $numbersPath -Value @(
        "0 0",
        "1 0",
        "3 4"
    ) -Encoding Ascii

    # Query a labeled index before and after saving. Exclude the query word.
    $res = Invoke-Demo -Arguments @("--vectors", $wordsPath, "--query", "king", "--k", "1", "--save", $indexPath)
    if ($res.ExitCode -ne 0) { throw "Expected exit code 0, got $($res.ExitCode): $($res.Output)" }
    if ($res.Output -notmatch "(?m)^\s*1\.\s+queen\s") { throw "Expected queen as top neighbor: $($res.Output)" }
    if ($res.Output -match "Recall@") { throw "Printed exact search metrics without --verify." }

    $res = Invoke-Demo -Arguments @("--load", $indexPath, "--query", "king", "--k", "1", "--verify")
    if ($res.ExitCode -ne 0) { throw "Expected exit code 0, got $($res.ExitCode): $($res.Output)" }
    if ($res.Output -notmatch "(?m)^\s*1\.\s+queen\s") { throw "Expected queen as top neighbor on load: $($res.Output)" }
    if ($res.Output -notmatch "Recall@1: 1\.0000") { throw "Expected Recall@1: 1.0000: $($res.Output)" }

    $res = Invoke-Demo -Arguments @("--load", $indexPath, "--interactive", "--k", "1") -StdinText "1`nking`n"
    if ($res.ExitCode -ne 0) { throw "Expected exit code 0, got $($res.ExitCode): $($res.Output)" }
    if ($res.Output -notmatch "Neighbors of 1" -or $res.Output -notmatch "Neighbors of king") {
        throw "Interactive output mismatch: $($res.Output)"
    }

    # Query coordinates directly with squared Euclidean distance.
    $res = Invoke-Demo -Arguments @("--vectors", $numbersPath, "--numeric", "--query-vector", "3 4", "--k", "1")
    if ($res.ExitCode -ne 0) { throw "Expected exit code 0, got $($res.ExitCode): $($res.Output)" }
    if ($res.Output -notmatch "(?m)^\s*1\.\s+vector 2\s+0\.0+\r?$") {
        throw "Expected vector 2 with 0.0 distance: $($res.Output)"
    }

    $res = Invoke-Demo -Arguments @("--dim", "4", "--limit", "20", "--queries", "2", "--k", "3")
    if ($res.ExitCode -ne 0) { throw "Expected exit code 0, got $($res.ExitCode): $($res.Output)" }
    if ($res.Output -notmatch "Recall@3:") { throw "Expected Recall@3 in benchmark output: $($res.Output)" }

    # Reject a bad input row, an unknown word, and an incomplete query vector.
    Copy-Item -Path $indexPath -Destination $originalPath
    Set-Content -Path $badPath -Value @("good 1 2", "bad 0") -Encoding Ascii
    $res = Invoke-Demo -Arguments @("--vectors", $badPath, "--save", $indexPath)
    if ($res.ExitCode -eq 0) { throw "Accepted an invalid word-vector row." }

    $idxBytes = [System.IO.File]::ReadAllBytes($indexPath)
    $origBytes = [System.IO.File]::ReadAllBytes($originalPath)
    if ([System.Linq.Enumerable]::SequenceEqual($idxBytes, $origBytes) -eq $false) {
        throw "Existing index was modified after failed save."
    }

    $res = Invoke-Demo -Arguments @("--load", $indexPath, "--query", "missing")
    if ($res.ExitCode -eq 0) { throw "Accepted a missing word." }

    $res = Invoke-Demo -Arguments @("--load", $indexPath, "--query-vector", "0")
    if ($res.ExitCode -eq 0) { throw "Accepted a query with too few coordinates." }

    Write-Output "CLI tests passed."
}
finally {
    if (Test-Path $tmp) {
        Remove-Item -Path $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}
