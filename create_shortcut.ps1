# Puts a "Phien dich hop" shortcut with the app icon on the Desktop. It starts the app
# with pythonw, so no console window flashes. Run run.bat once first (it creates .venv).
$app = $PSScriptRoot
$pythonw = Join-Path $app ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $pythonw)) {
    Write-Host "Run run.bat once first, so the app environment (.venv) exists."
    exit 1
}
$desktop = [Environment]::GetFolderPath("Desktop")
# WScript.Shell cannot save a path with Vietnamese letters: save under an ASCII name,
# then rename. The name is built from code points so this file stays plain ASCII.
$name = "Phi" + [char]0x00EA + "n d" + [char]0x1ECB + "ch h" + [char]0x1ECD + "p.lnk"
$tmp = Join-Path $desktop "meet-translator.lnk"
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($tmp)
$shortcut.TargetPath = $pythonw
$shortcut.Arguments = "app.py"
$shortcut.WorkingDirectory = $app
$shortcut.IconLocation = (Join-Path $app "icon.ico") + ",0"
$shortcut.Description = "Meeting translator EN -> VI"
$shortcut.Save()
$final = Join-Path $desktop $name
if (Test-Path -LiteralPath $final) { Remove-Item -LiteralPath $final }
Rename-Item -LiteralPath $tmp -NewName $name
Write-Host "Shortcut created on the Desktop."
