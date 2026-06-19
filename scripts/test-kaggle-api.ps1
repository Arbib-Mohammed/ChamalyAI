param(
  [Parameter(Mandatory = $true)]
  [string]$ApiUrl,

  [string]$Message = "شنو هو fine-tuning؟"
)

$ErrorActionPreference = "Stop"

$api = $ApiUrl.TrimEnd("/")
$headers = @{
  "ngrok-skip-browser-warning" = "true"
}

Write-Host "API: $api" -ForegroundColor Cyan

Write-Host "`n[1/4] Health..." -ForegroundColor Yellow
$health = Invoke-RestMethod "$api/api/health" -Headers $headers
$health | ConvertTo-Json -Depth 5

Write-Host "`n[2/4] Model status before load..." -ForegroundColor Yellow
$statusBefore = Invoke-RestMethod "$api/api/model/status" -Headers $headers
$statusBefore | ConvertTo-Json -Depth 5

if (-not $statusBefore.loaded) {
  Write-Host "`n[3/4] Loading model. This can take several minutes..." -ForegroundColor Yellow
  $load = Invoke-RestMethod -Method Post "$api/api/model/load" -Headers $headers
  $load | ConvertTo-Json -Depth 5
} else {
  Write-Host "`n[3/4] Model already loaded." -ForegroundColor Green
}

Write-Host "`n[4/4] Chat test..." -ForegroundColor Yellow
$body = @{
  message = $Message
  history = @()
  generation = @{
    temperature = 0.7
    top_p = 0.9
    top_k = 50
    max_new_tokens = 128
    min_new_tokens = 1
    repetition_penalty = 1.05
    do_sample = $true
  }
} | ConvertTo-Json -Depth 5

$response = Invoke-RestMethod `
  -Method Post `
  -Uri "$api/api/chat" `
  -Headers $headers `
  -ContentType "application/json" `
  -Body $body

$response | ConvertTo-Json -Depth 5
