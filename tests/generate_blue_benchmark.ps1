param(
    [ValidateSet('Images','Models')][string]$Stage = 'Images',
    [string]$Only = '',
    [ValidateSet('front','left','back','')][string]$View = '',
    [string]$Repair = ''
)
$ErrorActionPreference = 'Stop'
$cli = 'D:\Environments\Node\global\tripo.cmd'
$ai = 'D:\Output\AI\Blue-Hair-Benchmark'
$bench = 'D:\Output\3D\Blue-Hair-Groom\benchmark'
$refs = 'C:\Users\baitouwuya\.gemini\antigravity\brain\c3fc2c51-4459-4c8f-823f-2ae4cd196235\.user_uploaded'
$front = Join-Path $refs 'media_1795187889147_ac9203ad.jpg'
$side = Join-Path $refs 'media_1795187889157_28177835.jpg'
$back = Join-Path $refs 'media_1795187889106_c38fef42.jpg'
$common = 'One centered standalone wig on pure RGB 255 255 255 white, no ground shadow, objects, text, borders, head, skin, face, neck, mannequin or torso. Orthographic without perspective. Blue ahoge top near 4 percent canvas height, longest ringlet tips near 96 percent. Preserve sapphire to cobalt to icy blue locks, rounded cranial volume, pointed split M-bangs, layered Hime cheek locks and long spiral curls. The frontal face opening itself is empty pure white; below its chin show a shadowed dark midnight blue continuous lower rear curtain between the chest curls, not a white vertical gap.'
$keep = 'Preserve exactly the original white ruffled maid headband, both drooping ears, tiny light blue bow on the original side and the curved blue hair ahoge.'
$remove = 'Remove the white maid headband, both animal ears and the light-blue bow completely. Replace those areas with continuous blue hair, a smoothly rounded crown and a crisp center part from which bangs, sides and back flow. Keep the curved blue hair ahoge. Do not otherwise redesign the wig.'

function Invoke-Tripo([string[]]$CliArgs, [string]$Log) {
    $raw = & $cli @CliArgs
    if ($LASTEXITCODE -ne 0) { throw "Tripo failed ($LASTEXITCODE): $raw" }
    $raw | Set-Content -LiteralPath $Log -Encoding utf8
    return ($raw | ConvertFrom-Json)
}

function New-View([string]$Set, [string]$Camera, [string[]]$Inputs, [string]$Prompt) {
    if (($Only -and $Only -ne $Set) -or ($View -and $View -ne $Camera)) { return }
    $folder = Join-Path $ai $Set
    $dest = Join-Path $folder "$Camera.png"
    if ((Test-Path -LiteralPath $dest) -and -not $Repair) { return }
    $label = if ($Repair) { "$Camera-retry" } else { $Camera }
    $log = Join-Path $folder "generation\$label.json"
    $out = Join-Path $folder "generation\$label"
    New-Item -ItemType Directory -Path $out -Force | Out-Null
    if (Test-Path -LiteralPath $log) {
        $result = Get-Content -LiteralPath $log -Raw | ConvertFrom-Json
    } else {
        Write-Host "Image: $Set $label"
        $text = if ($Repair) { "$Prompt Highest priority correction: $Repair" } else { $Prompt }
        $args = @('generate','image-to-image') + $Inputs + @('--model','chat_image_2.5_sunburst',
            '-p','quality=xhigh','-p','size=2048x2048','-p','output_format=png','--prompt',$text,
            '--name',"blue_bench_${Set}_${label}",'-o',$out,'--timeout','900','--json','--yes','--no-open')
        $result = Invoke-Tripo $args $log
    }
    if ($result.status -ne 'success' -or 'generated_image.png' -notin $result.files) {
        throw "No generated image for $Set/$Camera in $log"
    }
    # Retry candidates are reviewed before replacing the accepted image.
    $target = if ($Repair) { Join-Path $folder "$Camera-retry.png" } else { $dest }
    if (-not (Test-Path -LiteralPath $target)) {
        Copy-Item -LiteralPath (Join-Path $result.output_dir 'generated_image.png') -Destination $target
    }
}

if ($Stage -eq 'Images') {
    $with = Join-Path $ai 'flat_with_headband'
    $without = Join-Path $ai 'flat_no_headband'
    New-View 'flat_with_headband' 'front' @($front,$back) "Edit image[1] into the exact straight-on front wig view. image[2] describes the lower rear curtain. Keep original flat 2D anime cel shading. $keep $common"
    New-View 'flat_with_headband' 'back' @($back,"$with\front.png") "Clean image[1] as the true straight-on rear orthographic view, not front or oblique. Keep the original continuous blue rear curtain and spiral hem. Match the vertical landmarks, framing and scale of image[2]. Flat 2D anime cel shading, no face visible from back. $keep $common"
    New-View 'flat_with_headband' 'left' @("$with\front.png",$side,"$with\back.png") "Render the exact same wig rotated exactly 90 degrees left from image[1]. A strict side silhouette facing IMAGE LEFT, projecting fringe on the left, long rear curls on the right. Only the near temple lock and ear visible; far-side details must be fully occluded. image[2] gives design but is a three-quarter angle; do NOT replicate its angle. image[3] gives rear volume and curled hem. Match normalized top/bottom heights and crown scale from the front and back. Flat 2D anime cel shading. $keep $common"
    foreach ($camera in @('front','back','left')) {
        $cameraSpec = switch ($camera) {
            'front' { 'True straight-on front. Keep the oval face opening visibly distinct from the dark filled area below the opening.' }
            'left' { 'True 90 degree orthographic left-facing profile. Frontal bangs project at image-left, the rear curtain at image-right. Only near cheek lock visible.' }
            'back' { 'True straight-on rear with a fully continuous hair curtain; no face opening visible.' }
        }
        $inputs = @("$with\$camera.png")
        if ($camera -ne 'front') { $inputs += "$without\front.png" }
        New-View 'flat_no_headband' $camera $inputs "Edit image[1], keep the flat 2D anime line art and the view exactly. $cameraSpec $remove $common"
    }
    foreach ($style in @('no_headband','with_headband')) {
        foreach ($camera in @('front','left','back')) {
            $headwear = if ($style -eq 'with_headband') { 'Keep the ruffled satin headband, plush ears and satin bow in-place, with the original outline.' } else { 'Hair only. No headwear, ears, bow or accessories.' }
            New-View "realistic_$style" $camera @("$ai\flat_$style\$camera.png") "Restyle image[1] into a realistic 3D studio-lit product wig, recoloring and shading within exactly the existing pixel-aligned subject outline. Keep all apertures, pose, orthographic angle, size, placement and directional silhouette identical. Preserve lock count and location; make the lock tiers and spiral ringlets volumetric satin with subtle fiber texture and realistic occlusion, no cartoon black outlines or new shapes. $headwear $common"
        }
    }
    return
}

$variants = [ordered]@{
    P2_Flat_NoHeadband = @('P2', 'flat_no_headband')
    P2_Realistic_NoHeadband = @('P2', 'realistic_no_headband')
    H31_Flat_WithHeadband = @('H3.1', 'flat_with_headband')
    H31_Realistic_WithHeadband = @('H3.1', 'realistic_with_headband')
    H31_Flat_NoHeadband = @('H3.1', 'flat_no_headband')
}
foreach ($variant in $variants.Keys) {
    if ($Only -and $Only -ne $variant) { continue }
    $model, $set = $variants[$variant]
    $out = Join-Path $bench $variant
    New-Item -ItemType Directory -Path $out -Force | Out-Null
    $log = Join-Path $out 'tripo.json'
    if (Test-Path -LiteralPath $log) { throw "$log already exists; use task get for a missing download" }
    $geometry = if ($model -eq 'P2') { 'face_limit=50000' } else { 'geometry_quality=detailed' }
    $modelArgs = @('make','front.png','left.png','back.png','--model',$model,'-p',$geometry,'-p','quad=false',
        '-p','texture=true','-p','pbr=true','-p','texture_quality=detailed','-p','export_uv=true',
        '-p','orientation=align_image','-o',$out,'--timeout','1200','--name',"blue_bench_$variant",'--json','--yes','--no-open')
    Push-Location -LiteralPath (Join-Path $ai $set)
    try {
        $plan = Invoke-Tripo ($modelArgs + '--dry-run') (Join-Path $out 'tripo_dry_run.json')
        $payload = $plan.steps[0].payload
        $views = @($payload.inputs | ForEach-Object { $_.PSObject.Properties.Name })
        $expected = if ($model -eq 'P2') { 'P2-20260801' } else { 'v3.1-20260211' }
        if (-not $plan.valid -or ($views -join ',') -ne 'front,left,back' -or $payload.model -ne $expected) {
            throw "Unverified dry-run view/alias mapping for $variant"
        }
        $result = Invoke-Tripo $modelArgs $log
        if ($result.status -ne 'success' -or -not $result.model_file -or -not (Test-Path -LiteralPath $result.model_file -PathType Leaf)) {
            throw "No downloaded model for $variant. See $log"
        }
    } finally {
        Pop-Location
    }
}
