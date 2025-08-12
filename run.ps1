Param(
  [Parameter(Mandatory = $true)] [string] $Image,
  [Parameter(Mandatory = $false)] [string] $Prompt = "",
  [Parameter(Mandatory = $false)] [string] $Audio = ""
)

$ErrorActionPreference = "Stop"

if (!(Test-Path ".venv")) {
  python -m venv .venv
}

& .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

# Install Torch CPU by default if not present
try {
  python -c "import torch; import torchvision; import torchaudio; print('torch ok')" | Out-Null
} catch {
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
}

if ($Audio -and $Audio -ne "") {
  python main.py --image $Image --audio $Audio
} else {
  if (-not $Prompt -or $Prompt -eq "") { throw "Provide -Prompt or -Audio" }
  python main.py --image $Image --prompt "$Prompt"
}


