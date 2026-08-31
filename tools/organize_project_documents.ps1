$ErrorActionPreference = "Stop"

function Ensure-Dir {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        New-Item -ItemType Directory -Path $Path | Out-Null
    }
}

function Move-IfExists {
    param(
        [string]$Source,
        [string]$Destination
    )

    if (Test-Path -LiteralPath $Source) {
        Ensure-Dir -Path $Destination
        try {
            Move-Item -LiteralPath $Source -Destination $Destination -Force
            Write-Host "Moved: $Source -> $Destination"
        }
        catch {
            Write-Warning "Skipped: $Source ($($_.Exception.Message))"
        }
    }
}

Ensure-Dir -Path "documents\submissions"
Ensure-Dir -Path "documents\temp_word_files"

Move-IfExists -Source "111111111(3)_final_with_appendix_c_dashboard.docx" -Destination "documents\submissions"
Move-IfExists -Source "Project Submission Pro(1)(1).docx" -Destination "documents\submissions"
Move-IfExists -Source "xiao_liu.docx" -Destination "documents\submissions"
Move-IfExists -Source "u5682991(1).pdf" -Destination "documents\submissions"
Move-IfExists -Source '~$ao_liu.docx' -Destination "documents\temp_word_files"
Move-IfExists -Source '~$oject Submission Pro.docx' -Destination "documents\temp_word_files"
Move-IfExists -Source "~WRL2109.tmp" -Destination "documents\temp_word_files"
Move-IfExists -Source "~WRL3833.tmp" -Destination "documents\temp_word_files"
