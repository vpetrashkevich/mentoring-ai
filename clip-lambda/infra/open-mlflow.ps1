<#
Open the MLflow UI in the browser. The signed link is valid for 5 minutes, so it is opened right away.

Usage (from any folder):
    powershell -ExecutionPolicy Bypass -File .\infra\open-mlflow.ps1
#>
[CmdletBinding()]
param(
    [string]$Region = "eu-north-1",
    [string]$TrackingServer = "clip-eval"
)

$ErrorActionPreference = "Stop"
$env:AWS_MAX_ATTEMPTS = "10"   # this network drops connections now and then
$env:AWS_RETRY_MODE = "standard"

$status = aws sagemaker describe-mlflow-tracking-server --region $Region --tracking-server-name $TrackingServer `
    --query TrackingServerStatus --output text
if ($LASTEXITCODE -ne 0) { throw "Cannot read tracking server '$TrackingServer'. Check the name, the region and your AWS login." }
if ($status -ne "Created") {
    throw "Tracking server is '$status', not 'Created'. If it is stopped: aws sagemaker start-mlflow-tracking-server --tracking-server-name $TrackingServer --region $Region"
}

$url = aws sagemaker create-presigned-mlflow-tracking-server-url --region $Region --tracking-server-name $TrackingServer `
    --expires-in-seconds 300 --session-expiration-duration-in-seconds 43200 --query AuthorizedUrl --output text
if ($LASTEXITCODE -ne 0 -or $url -notmatch "^https://") { throw "Could not create the presigned URL." }

Start-Process $url
Write-Host "Opened the MLflow UI. If the page says the token is invalid, run this script again."
