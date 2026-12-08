$ErrorActionPreference = 'Stop'
$env:GIT_TERMINAL_PROMPT = '0'
$env:GCM_INTERACTIVE = 'never'
$g = Join-Path $env:LOCALAPPDATA 'Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd'
$target = 'sahil@graphcr-worker'
$project = '--project=graphcr-reproduction'
$zone = '--zone=us-central1-a'
function Assert-Exit([string]$stage) {
    if ($LASTEXITCODE -ne 0) { throw "$stage exited with $LASTEXITCODE" }
}

$commit = (git rev-parse HEAD).Trim()
Assert-Exit 'Git HEAD'
$remote = git ls-remote origin refs/heads/main
Assert-Exit 'Git remote'
if (($remote -split '\s+')[0] -ne $commit) { throw 'Push the exact main commit before deployment.' }

$instance = & $g compute instances describe graphcr-worker $project $zone --format 'json(status,metadata.items)'
Assert-Exit 'Instance inspection'
$instance = $instance | ConvertFrom-Json
if ($instance.status -ne 'TERMINATED') { throw "Expected a stopped instance. Observed $($instance.status)." }
$previous = ($instance.metadata.items | Where-Object key -eq 'startup-script').value
if ($previous) { $previous | Set-Content tmp/v1-previous-startup.sh -NoNewline -Encoding utf8NoBOM }

$prior = Get-Content research/classifier_replacement/cloud_launch.json -Raw | ConvertFrom-Json
$budget = [double]$prior.authorized_compute_usd
$rate = [double]$prior.estimate_rate_usd_per_hour
$authorized = ([DateTimeOffset]::Parse($prior.deadline_ist)).ToUnixTimeSeconds()
& tar -czf tmp/v1-benchmark-inputs.tar.gz vendor/graphCR/graphCR data/independent_validation/settlements data/independent_validation/cora
Assert-Exit 'Input packaging'
$bundle = "tmp/v1-benchmark-$($commit.Substring(0,12)).bundle"
if (!(Test-Path $bundle)) { git bundle create $bundle main; Assert-Exit 'Git bundle' }
foreach ($artifact in @($bundle, 'tmp/v1-benchmark-inputs.tar.gz')) {
    $sum = (Get-FileHash $artifact -Algorithm SHA256).Hash.ToLowerInvariant()
    "$sum  $(Split-Path $artifact -Leaf)" | Add-Content tmp/v1-bench-transfer-$commit.sha256 -Encoding utf8NoBOM
}
$hashFile = "tmp/v1-bench-transfer-$commit.sha256"
$hashes = Get-Content $hashFile | Select-Object -Last 2
$hashes | Set-Content $hashFile -Encoding utf8NoBOM
$secret = ((@('protocol=https','host=github.com','') | git credential fill 2>$null) | Where-Object { $_ -like 'password=*' }) -replace '^password=',''
$headers = @{Authorization="Bearer $secret"; Accept='application/vnd.github+json'}
$metainfo = Invoke-RestMethod 'https://api.github.com/meta' -Headers $headers
$metainfo.ssh_keys | ForEach-Object { 'github.com ' + $_ } | Set-Content tmp/graphcr-v1-known-hosts -Encoding utf8NoBOM

$started = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$deadline = [Math]::Min($authorized, $started + 3600)
if (($deadline - $started) -lt 1200 -or (($deadline - $started) * $rate / 3600) -gt $budget) {
    throw 'Insufficient authorized time or compute budget.'
}
$guard = Get-Content research/v1_validation/boot_guard.template.sh -Raw
$guard = $guard.Replace('GRAPHCR_DEADLINE_PLACEHOLDER', "$deadline").Replace('GRAPHCR_INSTALL_CUTOFF_PLACEHOLDER', "$($started+900)")
$guard.Replace([string][char]13, '') | Set-Content tmp/v1-budget-guard.sh -NoNewline -Encoding utf8NoBOM
& $g compute instances add-metadata graphcr-worker $project $zone --metadata-from-file startup-script=tmp/v1-budget-guard.sh | Out-Host
Assert-Exit 'Boot failsafe staging'

$bootRequested = $false
try {
    $bootRequested = $true
    & $g compute instances start graphcr-worker $project $zone --quiet | Out-Host
    Assert-Exit 'Instance start'
    for ($attempt = 1; $attempt -le 9; $attempt++) {
        & $g compute ssh $target $project $zone --quiet --command 'true' 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { break }
        if ($attempt -eq 9) { throw 'SSH was not ready after VM startup.' }
        Start-Sleep -Seconds 7
    }
    & $g compute scp $bundle tmp/v1-benchmark-inputs.tar.gz $hashFile tmp/graphcr-v1-known-hosts "sahil@graphcr-worker:/home/sahil/" $project $zone --quiet | Out-Host
    Assert-Exit 'Artifact upload'
    $bundleName = Split-Path $bundle -Leaf
    $hashName = Split-Path $hashFile -Leaf
    $prepare = 'cd /home/sahil && sed -i ''s/\r$//'' {0} graphcr-v1-known-hosts && sha256sum -c {0} && git clone --branch main {1} GraphCR-V1-Validation && cd GraphCR-V1-Validation && tar -xzf ../v1-benchmark-inputs.tar.gz && test "$(git rev-parse HEAD)" = {2} && mkdir -p /home/sahil/.ssh && cp ../graphcr-v1-known-hosts /home/sahil/.ssh/ && (test -s /home/sahil/.ssh/graphcr-v1-publish.pub || ssh-keygen -q -t ed25519 -N "" -f /home/sahil/.ssh/graphcr-v1-publish) && cat /home/sahil/.ssh/graphcr-v1-publish.pub' -f $hashName,$bundleName,$commit
    $prep = & $g compute ssh $target $project $zone --quiet --command $prepare
    Assert-Exit 'Cloud source and input verification'
    $pub = ($prep | Where-Object { $_ -like 'ssh-ed25519 *' } | Select-Object -Last 1)
    if (!$pub) { throw 'VM did not provide a repository-scoped public key.' }
    $key = Invoke-WebRequest 'https://api.github.com/repos/MDSAHIL-HUSSAIN/GraphCR-Reproduction/keys' -Method Post -ContentType 'application/json' -Headers $headers -Body (@{title="GraphCR V1 benchmark $($commit.Substring(0,12))"; key=$pub; read_only=$false} | ConvertTo-Json) -SkipHttpErrorCheck
    if ($key.StatusCode -ne 201) { Write-Warning "GitHub deploy key creation returned $($key.StatusCode). Cloud reports will be retained on disk if synchronization fails." }
    $install = "sudo bash /home/sahil/GraphCR-V1-Validation/research/v1_validation/install_cloud.sh $commit $started $deadline $rate $budget"
    & $g compute ssh $target $project $zone --quiet --command $install | Out-Host
    Assert-Exit 'Persistent benchmark installation'
    [ordered]@{commit=$commit; start_epoch=$started; deadline_epoch=$deadline; compute_estimate_ceiling_usd=($deadline-$started)*$rate/3600; deploy_key_status=[int]$key.StatusCode} |
        ConvertTo-Json | Set-Content tmp/v1-benchmark-launch.json -Encoding utf8NoBOM
} catch {
    if ($bootRequested) { & $g compute instances stop graphcr-worker $project $zone --quiet | Out-Host }
    throw
}
