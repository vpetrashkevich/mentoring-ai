<#
Build the image, push it to ECR and point both Lambda functions at it.

Usage (from any folder):
    powershell -ExecutionPolicy Bypass -File .\infra\deploy-lambda.ps1
#>
[CmdletBinding()]
param(
    [string]$Region = "eu-north-1",
    [string]$Repository = "clip-lambda",
    [string[]]$Functions = @("clip-indexer", "clip-lambda-function"),
    [string]$UrlFunction = "clip-lambda-function",   # the function that serves the web page
    # Functions whose handler differs from the image CMD (search.app.lambda_handler)
    [hashtable]$Handlers = @{ "clip-indexer" = "indexing.indexer.sqs_handler" }
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)   # the build context is clip-lambda/, where the Dockerfile is
$env:AWS_MAX_ATTEMPTS = "10"   # this network drops connections now and then
$env:AWS_RETRY_MODE = "standard"

function Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }

# Windows PowerShell 5.1 does not stop on a failing native command, so check the exit code here.
function Run {
    param([scriptblock]$Command, [int]$Attempts = 1)
    $ErrorActionPreference = "Continue"   # PS 5.1: native stderr (podman progress) must not abort; exit code is checked below
    for ($i = 1; $i -le $Attempts; $i++) {
        & $Command
        if ($LASTEXITCODE -eq 0) { return }
        if ($i -lt $Attempts) { Write-Warning "Attempt $i failed, retrying in 5 s"; Start-Sleep -Seconds 5 }
    }
    throw "Command failed (exit code $LASTEXITCODE): $Command"
}

Step "Checking tools and AWS login"
foreach ($tool in "aws", "podman") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool is not installed or not in PATH" }
}
$account = aws sts get-caller-identity --query Account --output text
if ($LASTEXITCODE -ne 0 -or -not $account) { throw "AWS login failed. Refresh your credentials (aws sso login) and run again." }

$registry = "$account.dkr.ecr.$Region.amazonaws.com"
$image = "$registry/$Repository"
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"

Step "Building $image (tag $stamp)"
Run { podman build --platform linux/amd64 -t "${image}:$stamp" -t "${image}:latest" . }

Step "Pushing to ECR"
# Windows PowerShell 5.1 adds CR LF to piped text and podman takes it as part of the password, so send the token from a file.
$tokenFile = Join-Path $env:TEMP "ecr-token.txt"
try {
    Run -Attempts 3 {
        aws ecr get-login-password --region $Region | Set-Content -NoNewline -Encoding ascii $tokenFile
        if ($LASTEXITCODE -eq 0) { cmd /c "podman login --username AWS --password-stdin $registry < `"$tokenFile`"" }
    }
} finally { Remove-Item -Force $tokenFile -ErrorAction SilentlyContinue }
Run -Attempts 3 { podman push "${image}:$stamp" }
Run -Attempts 3 { podman push "${image}:latest" }

# Deploy by digest: Lambda pins a digest anyway, and this way it is exactly the image pushed above.
$digest = aws ecr describe-images --repository-name $Repository --region $Region `
    --image-ids imageTag=$stamp --query "imageDetails[0].imageDigest" --output text
if ($LASTEXITCODE -ne 0 -or $digest -notlike "sha256:*") { throw "Could not read the digest of ${image}:$stamp" }
$uri = "${image}@$digest"

foreach ($fn in $Functions) {
    Step "Updating $fn"
    Run { aws lambda update-function-code --function-name $fn --region $Region --image-uri $uri --query LastUpdateStatus --output text }
    Run { aws lambda wait function-updated --function-name $fn --region $Region }
    if ($Handlers.ContainsKey($fn)) {   # --image-config changes only the command, not the environment variables
        Run { aws lambda update-function-configuration --function-name $fn --region $Region --image-config "Command=$($Handlers[$fn])" --query LastUpdateStatus --output text }
        Run { aws lambda wait function-updated --function-name $fn --region $Region }
    }
    $running = aws lambda get-function --function-name $fn --region $Region --query Code.ResolvedImageUri --output text
    if ($running -notlike "*$digest") { throw "$fn runs a different image: $running" }
}

Step "Smoke test"
$url = aws lambda get-function-url-config --function-name $UrlFunction --region $Region --query FunctionUrl --output text
if ($LASTEXITCODE -ne 0 -or -not $url) {
    Write-Warning "$UrlFunction has no function URL, skipping the smoke test"
} else {
    try {
        # The first request after a deploy is a cold start and can take up to 30 s.
        $page = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 120
        if ($page.Content -notmatch "Lightbox") { throw "GET $url did not return the page" }
        # A landmark query that the index is sure about (top-1 about 0.31): the Bedrock fallback must stay out of it.
        $body = @{ query = "a photo of a castle" } | ConvertTo-Json -Compress
        $found = Invoke-RestMethod -Uri $url -Method Post -Body $body -ContentType "application/json" -TimeoutSec 120
        $count = @($found.results).Count
        if ($count -ne 5 -or $found.source -ne "index") { throw "Search returned $count results from '$($found.source)', expected 5 from 'index'" }
    } catch {
        Write-Error "Deployed, but the smoke test failed: $_"
        exit 1
    }
    Write-Host "Page and search work: $url" -ForegroundColor Green
}

Write-Host "`nDone. Image ${image}:$stamp ($digest)" -ForegroundColor Green
