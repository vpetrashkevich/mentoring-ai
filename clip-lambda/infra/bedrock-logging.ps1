<#
Turn Bedrock model invocation logging on (or off) for the region. CloudFormation cannot manage this setting.

Privacy rule: TEXT only. Prompts and answers go to a CloudWatch log group (kept 30 days); image, embedding and video data
are NOT delivered, so the photos that the judge looks at never reach the log.

Usage (from any folder):
    powershell -ExecutionPolicy Bypass -File .\infra\bedrock-logging.ps1            # enable (safe to run again)
    powershell -ExecutionPolicy Bypass -File .\infra\bedrock-logging.ps1 -Disable   # switch the logging off
#>
[CmdletBinding()]
param(
    [string]$Region = "eu-north-1",
    [string]$LogGroup = "/aws/bedrock/model-invocations",
    [string]$RoleName = "BedrockInvocationLoggingRole",
    [int]$RetentionDays = 30,
    [switch]$Disable
)

$ErrorActionPreference = "Stop"
$env:AWS_MAX_ATTEMPTS = "10"   # this network drops connections now and then
$env:AWS_RETRY_MODE = "standard"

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

if (-not (Get-Command aws -ErrorAction SilentlyContinue)) { throw "aws is not installed or not in PATH" }
$account = aws sts get-caller-identity --query Account --output text
if ($LASTEXITCODE -ne 0 -or -not $account) { throw "AWS login failed. Refresh your credentials and run again." }

if ($Disable) {
    Step "Turning model invocation logging off"
    Run { aws bedrock delete-model-invocation-logging-configuration --region $Region } -Attempts 3
    Write-Host "Done. The log group $LogGroup and the role $RoleName are kept." -ForegroundColor Green
    return
}

Step "Creating the log group $LogGroup ($RetentionDays days)"
$exists = aws logs describe-log-groups --region $Region --log-group-name-prefix $LogGroup --query "logGroups[?logGroupName=='$LogGroup'] | length(@)" --output text
if ($exists -eq "0") { Run { aws logs create-log-group --region $Region --log-group-name $LogGroup } -Attempts 3 }
Run { aws logs put-retention-policy --region $Region --log-group-name $LogGroup --retention-in-days $RetentionDays } -Attempts 3

Step "Creating the role $RoleName"
$trust = @{ Version = "2012-10-17"; Statement = @(@{
    Effect = "Allow"; Principal = @{ Service = "bedrock.amazonaws.com" }; Action = "sts:AssumeRole"
    Condition = @{ StringEquals = @{ "aws:SourceAccount" = $account }
                   ArnLike = @{ "aws:SourceArn" = "arn:aws:bedrock:${Region}:${account}:*" } } }) }
$policy = @{ Version = "2012-10-17"; Statement = @(@{
    Effect = "Allow"; Action = @("logs:CreateLogStream", "logs:PutLogEvents")
    Resource = "arn:aws:logs:${Region}:${account}:log-group:${LogGroup}:*" }) }
$tmp = Join-Path $env:TEMP "bedrock-logging"
New-Item -ItemType Directory -Force $tmp | Out-Null
($trust | ConvertTo-Json -Depth 10 -Compress) | Set-Content -Encoding ascii "$tmp\trust.json"
($policy | ConvertTo-Json -Depth 10 -Compress) | Set-Content -Encoding ascii "$tmp\policy.json"
$roleExists = aws iam list-roles --query "Roles[?RoleName=='$RoleName'] | length(@)" --output text
if ($roleExists -eq "0") { Run { aws iam create-role --role-name $RoleName --assume-role-policy-document "file://$tmp/trust.json" --output text --query Role.Arn } -Attempts 3 }
Run { aws iam put-role-policy --role-name $RoleName --policy-name write-logs --policy-document "file://$tmp/policy.json" } -Attempts 3
$roleArn = aws iam get-role --role-name $RoleName --query Role.Arn --output text

Step "Turning model invocation logging on (text only)"
$config = @{
    cloudWatchConfig = @{ logGroupName = $LogGroup; roleArn = $roleArn }
    textDataDeliveryEnabled = $true
    imageDataDeliveryEnabled = $false
    embeddingDataDeliveryEnabled = $false
    videoDataDeliveryEnabled = $false
    audioDataDeliveryEnabled = $false
}
($config | ConvertTo-Json -Depth 10 -Compress) | Set-Content -Encoding ascii "$tmp\config.json"
# A new role needs a few seconds to be visible to Bedrock, so retry.
Run { aws bedrock put-model-invocation-logging-configuration --region $Region --logging-config "file://$tmp/config.json" } -Attempts 6
Remove-Item -Recurse -Force $tmp

Write-Host "`nDone. Current setting:" -ForegroundColor Green
aws bedrock get-model-invocation-logging-configuration --region $Region --output json
