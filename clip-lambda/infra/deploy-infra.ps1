<#
Create or update the SageMaker infrastructure (three CloudFormation stacks), or delete the paid part of it.

Usage (from any folder):
    powershell -ExecutionPolicy Bypass -File .\infra\deploy-infra.ps1             # create / update everything
    powershell -ExecutionPolicy Bypass -File .\infra\deploy-infra.ps1 -Teardown   # delete the sagemaker and network stacks

Order: network -> storage-iam -> sagemaker. Teardown goes in reverse and keeps the storage-iam stack:
it costs nothing per hour and its buckets keep your data. The NAT gateway and the tracking server are the hourly items.
#>
[CmdletBinding()]
param(
    [string]$Region = "eu-north-1",
    [switch]$Teardown
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:AWS_MAX_ATTEMPTS = "10"   # this network drops connections now and then
$env:AWS_RETRY_MODE = "standard"

$Network = "clip-network"
$Storage = "clip-storage"
$SageMaker = "clip-sagemaker"

function Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }

# Windows PowerShell 5.1 does not stop on a failing native command, so check the exit code here.
function Run {
    param([scriptblock]$Command, [int]$Attempts = 1)
    for ($i = 1; $i -le $Attempts; $i++) {
        & $Command
        if ($LASTEXITCODE -eq 0) { return }
        if ($i -lt $Attempts) { Write-Warning "Attempt $i failed, retrying in 5 s"; Start-Sleep -Seconds 5 }
    }
    throw "Command failed (exit code $LASTEXITCODE): $Command"
}

# Prints "None" (not an error) when the stack does not exist.
function Get-StackStatus($name) {
    aws cloudformation list-stacks --region $Region `
        --query "StackSummaries[?StackName=='$name' && StackStatus!='DELETE_COMPLETE'].StackStatus | [0]" --output text
}

# CloudFormation cannot delete a tracking server that is running or still stopping: stop it and wait for "Stopped".
function Stop-TrackingServer($name = "clip-eval") {
    for ($i = 0; $i -lt 60; $i++) {
        $status = aws sagemaker describe-mlflow-tracking-server --region $Region --tracking-server-name $name `
            --query TrackingServerStatus --output text
        if ($LASTEXITCODE -ne 0) { return }   # the server does not exist (any more)
        if ($status -in "Stopped", "Created_Failed", "Deleting") { return }
        if ($status -in "Created", "Updated") {
            Step "Stopping tracking server $name"
            Run { aws sagemaker stop-mlflow-tracking-server --region $Region --tracking-server-name $name } -Attempts 3
        }
        Write-Host "Tracking server is '$status', waiting..."
        Start-Sleep -Seconds 20
    }
    throw "Tracking server $name did not reach 'Stopped' in 20 minutes."
}

# Deleting a domain leaves its home file system (EFS) behind. Its mount target keeps the private subnet in use,
# so the network stack cannot be deleted until the file system is gone. It holds only the Studio home folders.
function Remove-HomeFileSystem($domainId) {
    if (-not $domainId -or $domainId -eq "None") { return }
    $ids = aws efs describe-file-systems --region $Region --output text `
        --query "FileSystems[?Tags[?Key=='ManagedByAmazonSageMakerResource' && ends_with(Value, '/$domainId')]].FileSystemId"
    foreach ($fs in ($ids -split "\s+" | Where-Object { $_ })) {
        Step "Deleting the home file system $fs of domain $domainId"
        $targets = aws efs describe-mount-targets --region $Region --file-system-id $fs --query "MountTargets[].MountTargetId" --output text
        foreach ($target in ($targets -split "\s+" | Where-Object { $_ })) {
            Run { aws efs delete-mount-target --region $Region --mount-target-id $target } -Attempts 3
        }
        for ($i = 0; $i -lt 30; $i++) {   # the file system can be deleted only after its mount targets are gone
            $left = aws efs describe-mount-targets --region $Region --file-system-id $fs --query "length(MountTargets)" --output text
            if ($left -eq "0") { break }
            Start-Sleep -Seconds 10
        }
        Run { aws efs delete-file-system --region $Region --file-system-id $fs } -Attempts 3
    }
}

function Remove-Stack($name) {
    $status = Get-StackStatus $name
    if ($status -eq "None") { Write-Host "$name does not exist, nothing to delete."; return }
    Step "Deleting $name (status $status)"
    Run { aws cloudformation delete-stack --region $Region --stack-name $name } -Attempts 3
    Run { aws cloudformation wait stack-delete-complete --region $Region --stack-name $name } -Attempts 3
}

function Deploy-Stack($name, $templateFile, $parameters = @()) {
    $template = Join-Path $PSScriptRoot $templateFile
    Step "Validating $templateFile"
    $templateUri = "file://" + ($template -replace "\\", "/")
    Run { aws cloudformation validate-template --region $Region --template-body $templateUri --output text --query "Description" } -Attempts 3

    # A stack whose first creation failed stays in ROLLBACK_COMPLETE and cannot be updated: delete it first.
    if ((Get-StackStatus $name) -eq "ROLLBACK_COMPLETE") { Remove-Stack $name }

    Step "Deploying $name (this can take a while)"
    $arguments = @("cloudformation", "deploy", "--region", $Region, "--stack-name", $name,
                   "--template-file", $template, "--capabilities", "CAPABILITY_IAM", "--no-fail-on-empty-changeset")
    if ($parameters.Count) { $arguments += @("--parameter-overrides") + $parameters }
    Run { aws @arguments } -Attempts 2

    aws cloudformation describe-stacks --region $Region --stack-name $name --query "Stacks[0].Outputs" --output table
}

Step "Checking tools and AWS login"
if (-not (Get-Command aws -ErrorAction SilentlyContinue)) { throw "aws is not installed or not in PATH" }
$account = aws sts get-caller-identity --query Account --output text
if ($LASTEXITCODE -ne 0 -or -not $account) { throw "AWS login failed. Refresh your credentials and run again." }

if ($Teardown) {
    Write-Warning "Before deleting the domain, delete its spaces and apps in Studio, otherwise the stack deletion can fail."
    $domainId = aws sagemaker list-domains --region $Region --query "Domains[?DomainName=='clip-mlops'].DomainId | [0]" --output text
    Stop-TrackingServer
    Remove-Stack $SageMaker
    Remove-HomeFileSystem $domainId
    Remove-Stack $Network
    Write-Host "`nDone. The $Storage stack and the buckets are kept." -ForegroundColor Green
    return
}

Deploy-Stack $Network "network.yaml"
Deploy-Stack $Storage "storage-iam.yaml"
Deploy-Stack $SageMaker "sagemaker.yaml" @("NetworkStackName=$Network", "StorageStackName=$Storage")

Write-Host "`nDone. Next:" -ForegroundColor Green
Write-Host "  1. Attach the MlflowClientPolicyArn from the $Storage outputs to your own IAM user or role."
Write-Host "  2. Use TrackingServerArn from the $SageMaker outputs as the MLflow tracking URI."
Write-Host "  3. Stop the tracking server when idle: aws sagemaker stop-mlflow-tracking-server --tracking-server-name clip-eval --region $Region"
