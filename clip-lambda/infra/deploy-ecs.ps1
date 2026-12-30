<#
ECS Fargate demo: permanent base, worker cut-over, gateway, and the on-demand search stand.
Every mode that changes AWS prints what it will cost and waits for you to type yes (use -Yes to skip).

  -Base      build + push the image, create/update the stack clip-ecs-base (needs -DatasetPlaces)
  -Smoke     upload one photo, wait until the worker indexes it, delete it (about 0.03 USD)
  -CutOver   disable the Lambda event source mapping: the worker takes over the queue
  -Rollback  enable the Lambda mapping again
  -Gateway   package demo/gateway.py and create/update the stack clip-ecs-gateway
  -Up        create the demo stack (ALB + search task), print its address (about 0.06 USD per session)
  -Down      delete the demo stack
  -Teardown  delete demo, gateway and base stacks (the ECR repo must be empty: it is emptied here)

Usage: powershell -ExecutionPolicy Bypass -File .\infra\deploy-ecs.ps1 -Base -DatasetPlaces s3://bucket/key
#>
[CmdletBinding()]
param(
    [switch]$Base, [switch]$Smoke, [switch]$CutOver, [switch]$Rollback, [switch]$Gateway,
    [switch]$Up, [switch]$Down, [switch]$Teardown, [switch]$Yes,
    [string]$DatasetPlaces = "",
    [string]$Region = "eu-north-1",
    [string]$VpcId = "vpc-0a7de4ac118c1b36a",
    [string[]]$Subnets = @("subnet-058c1f87ddedac60a", "subnet-03437c9217829fa5a", "subnet-003912e795478bfb4"),
    [string]$ImagesBucket = "clip-images-mentoring-ai",
    [string]$VectorBucket = "clip-vectors-mentoring-ai",
    [string]$VectorIndex = "clip-vit-b32-cosine",
    [string]$IndexerFunction = "clip-indexer",
    [string]$MappingUuid = "507d1064-71ec-4fe6-ab3e-7bbd5080c007"
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$env:AWS_MAX_ATTEMPTS = "10"
$env:AWS_RETRY_MODE = "standard"
$tokenFile = Join-Path $PSScriptRoot ".demo-token"      # git-ignored; never printed

function Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }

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

function Confirm-Cost($text) {
    Write-Host "`nCOST: $text" -ForegroundColor Yellow
    if (-not $Yes -and (Read-Host "Type yes to continue") -ne "yes") { throw "Cancelled" }
}

function Get-Token {
    if (-not (Test-Path $tokenFile)) {
        $bytes = New-Object byte[] 24
        [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
        [IO.File]::WriteAllText($tokenFile, ([BitConverter]::ToString($bytes) -replace "-", "").ToLower())
    }
    (Get-Content $tokenFile -Raw).Trim()
}

function Stack-Output($stack, $key) {
    aws cloudformation describe-stacks --stack-name $stack --region $Region `
        --query "Stacks[0].Outputs[?OutputKey=='$key'].OutputValue" --output text
}

$account = aws sts get-caller-identity --query Account --output text
if ($LASTEXITCODE -ne 0 -or -not $account) { throw "AWS login failed" }

if ($Base) {
    if (-not $DatasetPlaces) { throw "-DatasetPlaces s3://bucket/key is required (copy it from the clip-indexer environment)" }
    Confirm-Cost "ECR storage about 0.25 USD/month for the image, alarms about 0.3 USD/month, nothing while no task runs. Total about 1 USD/month."
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    # The repository is created by the stack, but the image can only be pushed after it exists: create the stack first with a dummy tag.
    Step "Stack clip-ecs-base (first pass)"
    $params = @("ImageTag=$stamp", "VpcId=$VpcId", "Subnets=$($Subnets -join ',')", "ImagesBucket=$ImagesBucket",
                "VectorBucket=$VectorBucket", "VectorIndex=$VectorIndex", "DatasetPlaces=$DatasetPlaces")
    Run { aws cloudformation deploy --stack-name clip-ecs-base --template-file "$PSScriptRoot\ecs-base.yaml" --region $Region `
          --capabilities CAPABILITY_NAMED_IAM --no-fail-on-empty-changeset --parameter-overrides $params }
    $repo = Stack-Output clip-ecs-base RepoUri
    $registry = $repo.Split("/")[0]
    Step "Building $repo (tag $stamp)"
    Set-Location $root
    Run { podman build --platform linux/amd64 -f Dockerfile.ecs -t "${repo}:$stamp" . }
    Step "Pushing"
    $tmp = Join-Path $env:TEMP "ecr-token.txt"
    try {
        Run -Attempts 3 {
            aws ecr get-login-password --region $Region | Set-Content -NoNewline -Encoding ascii $tmp
            if ($LASTEXITCODE -eq 0) { cmd /c "podman login --username AWS --password-stdin $registry < `"$tmp`"" }
        }
    } finally { Remove-Item -Force $tmp -ErrorAction SilentlyContinue }
    Run -Attempts 3 { podman push "${repo}:$stamp" }
    $digest = aws ecr describe-images --repository-name clip-ecs --region $Region --image-ids imageTag=$stamp --query "imageDetails[0].imageDigest" --output text
    if ($digest -notlike "sha256:*") { throw "Could not read the digest of the pushed image" }
    Write-Host "Pushed ${repo}:$stamp ($digest)" -ForegroundColor Green
}

if ($Smoke) {
    Confirm-Cost "about 0.03 USD (one worker start: 2 vCPU / 4 GB for about 12 minutes). The test photo is deleted afterwards."
    $key = "ecs-test/smoke-$(Get-Date -Format yyyyMMddHHmmss).jpg"
    $file = Join-Path $env:TEMP "smoke.jpg"
    Add-Type -AssemblyName System.Drawing
    $bmp = New-Object System.Drawing.Bitmap 64, 48; $bmp.Save($file, [Drawing.Imaging.ImageFormat]::Jpeg); $bmp.Dispose()
    Run { aws s3 cp $file "s3://$ImagesBucket/$key" --region $Region --only-show-errors }
    Step "Waiting for the worker (task start 1-2 min + model load)"
    $deadline = (Get-Date).AddMinutes(10)
    do {
        Start-Sleep -Seconds 20
        $hit = aws s3vectors get-vectors --vector-bucket-name $VectorBucket --index-name $VectorIndex --keys $key --region $Region --query "vectors[0].key" --output text 2>$null
    } while ($hit -ne $key -and (Get-Date) -lt $deadline)
    Run { aws s3 rm "s3://$ImagesBucket/$key" --region $Region --only-show-errors }
    if ($hit -ne $key) { throw "The worker did not index the smoke photo in 10 minutes: check the log group /ecs/clip-ecs" }
    Write-Host "Worker indexed $key (the delete event removes the vector)" -ForegroundColor Green
}

if ($CutOver) {
    Step "Disabling the Lambda mapping $MappingUuid"
    Run { aws lambda update-event-source-mapping --uuid $MappingUuid --no-enabled --region $Region --query State --output text }
}
if ($Rollback) {
    Step "Enabling the Lambda mapping $MappingUuid"
    Run { aws lambda update-event-source-mapping --uuid $MappingUuid --enabled --region $Region --query State --output text }
}

if ($Gateway) {
    Confirm-Cost "fractions of a cent per month (a small Lambda and one EventBridge rule)."
    $build = Join-Path $env:TEMP "clip-ecs-gateway"
    Remove-Item -Recurse -Force $build -ErrorAction SilentlyContinue
    New-Item -ItemType Directory $build | Out-Null
    Copy-Item "$root\demo\gateway.py", "$PSScriptRoot\ecs-demo.yaml" $build
    $zip = Join-Path $env:TEMP "clip-ecs-gateway.zip"
    Remove-Item -Force $zip -ErrorAction SilentlyContinue
    Compress-Archive -Path "$build\*" -DestinationPath $zip
    $bucket = "ml-data-$account-$Region"
    $codeKey = "deploy/clip-ecs-gateway-$(Get-Date -Format yyyyMMddHHmmss).zip"
    Run { aws s3 cp $zip "s3://$bucket/$codeKey" --region $Region --only-show-errors }
    $token = Get-Token
    Run { aws cloudformation deploy --stack-name clip-ecs-gateway --template-file "$PSScriptRoot\ecs-gateway.yaml" --region $Region `
          --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset `
          --parameter-overrides "CodeBucket=$bucket" "CodeKey=$codeKey" "DemoToken=$token" }
    Write-Host "Gateway: $(Stack-Output clip-ecs-gateway GatewayUrl)?token=<contents of infra\.demo-token>" -ForegroundColor Green
}

if ($Up) {
    Confirm-Cost "about 0.06 USD for a session (ALB 0.033 USD/h + search task 0.059 USD/h, about 0.65 h). It is deleted after 30 minutes idle by the gateway, or run -Down."
    $token = Get-Token
    Step "Creating stack clip-ecs-demo (ALB 2-3 min, task 2-4 min)"
    $started = Get-Date
    Run { aws cloudformation deploy --stack-name clip-ecs-demo --template-file "$PSScriptRoot\ecs-demo.yaml" --region $Region `
          --role-arn (Stack-Output clip-ecs-base CfnRoleArn) --no-fail-on-empty-changeset --parameter-overrides "DemoToken=$token" }
    $alb = Stack-Output clip-ecs-demo AlbDns
    Write-Host ("Stack ready in {0:N0} s. Waiting for the model to load, checking /health" -f ((Get-Date) - $started).TotalSeconds)
    $deadline = (Get-Date).AddMinutes(8)
    while ((Get-Date) -lt $deadline) {
        try { if ((Invoke-WebRequest "http://$alb/health" -Headers @{ "X-Demo-Token" = $token } -UseBasicParsing -TimeoutSec 10).StatusCode -eq 200) { break } } catch { Start-Sleep -Seconds 10 }
    }
    Write-Host ("Demo ready {0:N0} s after the request: http://$alb (send header X-Demo-Token)" -f ((Get-Date) - $started).TotalSeconds) -ForegroundColor Green
}

if ($Down -or $Teardown) {
    Step "Deleting clip-ecs-demo"
    Run { aws cloudformation delete-stack --stack-name clip-ecs-demo --region $Region }
    Run { aws cloudformation wait stack-delete-complete --stack-name clip-ecs-demo --region $Region }
}

if ($Teardown) {
    foreach ($stack in "clip-ecs-gateway", "clip-ecs-base") {
        Step "Deleting $stack"
        if ($stack -eq "clip-ecs-base") {
            $ids = aws ecr list-images --repository-name clip-ecs --region $Region --query "imageIds[*]" --output json
            if ($ids -ne "[]") { Run { aws ecr batch-delete-image --repository-name clip-ecs --region $Region --image-ids $ids --query "failures" --output text } }
        }
        Run { aws cloudformation delete-stack --stack-name $stack --region $Region }
        Run { aws cloudformation wait stack-delete-complete --stack-name $stack --region $Region }
    }
}
