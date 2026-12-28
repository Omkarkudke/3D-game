# Draws signboards / hoardings with Windows GDI+ (proper Marathi / Devanagari text shaping).
# Called by fetch_data.py with a UTF-8 JSON spec: [{path,w,h,bg1,bg2,fg,l1,l2,split}, ...]
param([Parameter(Mandatory = $true)][string]$Spec)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing

function Get-Col($a) { [System.Drawing.Color]::FromArgb([int]$a[0], [int]$a[1], [int]$a[2]) }

function Write-FitText($g, [string]$text, [int]$maxSize, $rect, $color) {
    $size = $maxSize
    while ($true) {
        $font = New-Object System.Drawing.Font("Nirmala UI", [single]$size, [System.Drawing.FontStyle]::Bold, [System.Drawing.GraphicsUnit]::Pixel)
        $m = $g.MeasureString($text, $font)
        if (($m.Width -le $rect.Width * 0.92 -and $m.Height -le $rect.Height * 1.1) -or $size -le 10) { break }
        $font.Dispose()
        $size -= 2
    }
    $sf = New-Object System.Drawing.StringFormat
    $sf.Alignment = [System.Drawing.StringAlignment]::Center
    $sf.LineAlignment = [System.Drawing.StringAlignment]::Center
    $brush = New-Object System.Drawing.SolidBrush($color)
    $g.DrawString($text, $font, $brush, $rect, $sf)
    $brush.Dispose(); $font.Dispose(); $sf.Dispose()
}

$items = [IO.File]::ReadAllText($Spec, [Text.Encoding]::UTF8) | ConvertFrom-Json
foreach ($it in $items) {
    $w = [int]$it.w; $h = [int]$it.h
    $bmp = New-Object System.Drawing.Bitmap($w, $h)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $full = New-Object System.Drawing.Rectangle(0, 0, $w, $h)
    $br = New-Object System.Drawing.Drawing2D.LinearGradientBrush($full, (Get-Col $it.bg1), (Get-Col $it.bg2), [single]90)
    $g.FillRectangle($br, $full)
    $fg = Get-Col $it.fg
    $b = [int]([Math]::Max(3, $h * 0.035))
    $pen = New-Object System.Drawing.Pen($fg, $b)
    $g.DrawRectangle($pen, $b, $b, $w - 2 * $b, $h - 2 * $b)
    $split = [double]$it.split
    $r1 = New-Object System.Drawing.RectangleF(0, [single]($h * 0.06), [single]$w, [single]($h * ($split - 0.06)))
    $r2 = New-Object System.Drawing.RectangleF(0, [single]($h * $split), [single]$w, [single]($h * (0.94 - $split)))
    Write-FitText $g $it.l1 ([int]($h * 0.5)) $r1 $fg
    if ($it.l2) { Write-FitText $g $it.l2 ([int]($h * 0.2)) $r2 $fg }
    $bmp.Save($it.path, [System.Drawing.Imaging.ImageFormat]::Png)
    $pen.Dispose(); $br.Dispose(); $g.Dispose(); $bmp.Dispose()
}
Write-Host "boards: $($items.Count)"
