param(
    [Parameter(Mandatory = $true)][string]$ProjectId,
    [string]$Region = "europe-west3",
    [string]$ServiceName = "finitum-gate",
    [string]$EnvFile = ".env.github-app"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $EnvFile)) {
    throw "Missing $EnvFile. Run the 1-click setup wizard first (see README.md)."
}

$vars = @{}
Get-Content $EnvFile | Where-Object { $_ -match "^[A-Z0-9_]+=" } | ForEach-Object {
    $parts = $_ -split "=", 2
    $vars[$parts[0]] = $parts[1]
}

Write-Host "1. Enabling Cloud Run, Cloud Build, Artifact Registry, and Secret Manager on $ProjectId..."
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com --project $ProjectId

foreach ($sec in @(
    @{ Name = "finitum-gh-private-key"; Value = $vars["FINITUM_GH_PRIVATE_KEY"] },
    @{ Name = "finitum-gh-webhook-secret"; Value = $vars["FINITUM_GH_WEBHOOK_SECRET"] }
)) {
    $exists = gcloud secrets describe $sec.Name --project $ProjectId 2>$null
    if ($LASTEXITCODE -ne 0) {
        gcloud secrets create $sec.Name --replication-policy="automatic" --project $ProjectId | Out-Null
    }
    $sec.Value | gcloud secrets versions add $sec.Name --data-file=- --project $ProjectId | Out-Null
}

Write-Host "2. Building and deploying $ServiceName to Cloud Run ($Region, minScale=0)..."
gcloud run deploy $ServiceName `
    --project $ProjectId `
    --region $Region `
    --source . `
    --dockerfile deploy/cloudrun/Dockerfile `
    --allow-unauthenticated `
    --min-instances 0 `
    --max-instances 5 `
    --memory 512Mi `
    --cpu 1 `
    --set-env-vars "FINITUM_GH_APP_ID=$($vars['FINITUM_GH_APP_ID']),FINITUM_GH_APP_SLUG=$($vars['FINITUM_GH_APP_SLUG'])" `
    --set-secrets "FINITUM_GH_PRIVATE_KEY=finitum-gh-private-key:latest,FINITUM_GH_WEBHOOK_SECRET=finitum-gh-webhook-secret:latest"

$url = gcloud run services describe $ServiceName --project $ProjectId --region $Region --format "value(status.url)"
Write-Host "`nLIVE WEBHOOK URL: $url/webhooks/github" -ForegroundColor Green
Write-Host "Paste that URL into https://github.com/settings/apps/$($vars['FINITUM_GH_APP_SLUG']) -> Webhook URL."
