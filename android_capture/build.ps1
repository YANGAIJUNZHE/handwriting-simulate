# Use the existing distribution without downloading a second Gradle.
$ErrorActionPreference = 'Stop'
$gradle = Get-ChildItem -Path "$HOME\.gradle\wrapper\dists\gradle-8.11.1-bin\*\gradle-8.11.1\bin\gradle.bat" |
    Select-Object -First 1
if (!$gradle) { throw 'Gradle 8.11.1 not found in the Gradle wrapper cache.' }
$isolated = $args.Count -gt 0 -and $args[0] -eq '-Isolated'
[string[]]$tasks = if ($isolated) { $args | Select-Object -Skip 1 } else { $args }
if (!$tasks) { $tasks = @('--offline', 'testDebugUnitTest', 'assembleDebug') }
$before = @{}
foreach ($name in 'JAVA_HOME','GRADLE_USER_HOME','ANDROID_USER_HOME') {
    $before[$name] = [Environment]::GetEnvironmentVariable($name)
}
$properties = Join-Path $PSScriptRoot 'local.properties'
$original = $null
try {
    if (!$env:JAVA_HOME -and (Test-Path 'D:\openjdk\bin\javac.exe')) { $env:JAVA_HOME = 'D:\openjdk' }
    # Use the same debug certificate across normal and isolated rebuilds.
    $env:ANDROID_USER_HOME = Join-Path $PSScriptRoot '.android'
    if ($isolated) {
        # On read-only Windows hosts javac can fail in ZipFileSystem.close().
        # Mirror only API 35, the selected tools and the offline dependency cache.
        $env:GRADLE_USER_HOME = Join-Path $PSScriptRoot '.gradle-home'
        $sdk = Join-Path $PSScriptRoot '.gradle\sdk'
        $source = Join-Path $HOME 'AppData\Local\Android\Sdk'
        foreach ($part in 'platforms\android-35','build-tools\35.0.0','platform-tools') {
            $dest = Join-Path $sdk $part
            if (!(Test-Path -LiteralPath $dest)) {
                New-Item -ItemType Directory -Path (Split-Path $dest) -Force | Out-Null
                Copy-Item -LiteralPath (Join-Path $source $part) -Destination $dest -Recurse
            }
        }
        $modules = Join-Path $env:GRADLE_USER_HOME 'caches\modules-2'
        New-Item -ItemType Directory -Path $modules -Force | Out-Null
        foreach ($part in 'files-2.1','metadata-2.107','resources-2.1') {
            if (!(Test-Path -LiteralPath (Join-Path $modules $part))) {
                Copy-Item -LiteralPath "$HOME\.gradle\caches\modules-2\$part" -Destination $modules -Recurse
            }
        }
        $original = [IO.File]::ReadAllBytes($properties)
        Set-Content -LiteralPath $properties -Value "sdk.dir=$($sdk.Replace('\','/'))" -Encoding ascii
    }
    & $gradle.FullName -p $PSScriptRoot @tasks
    $code = $LASTEXITCODE
} finally {
    if ($original) { [IO.File]::WriteAllBytes($properties, $original) }
    foreach ($name in $before.Keys) { [Environment]::SetEnvironmentVariable($name, $before[$name]) }
}
exit $code
