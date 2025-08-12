.PHONY: venv deps torch run clean

venv:
	python -m venv .venv

deps:
	. .venv/bin/activate && pip install -r requirements.txt

torch:
	. .venv/bin/activate && pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

run:
	@[ -n "$(IMG)" ] || (echo "Provide IMG=path/to/face.jpg" && exit 1)
	@[ -n "$(PROMPT)" ] || (echo "Provide PROMPT=\"text...\"" && exit 1)
	. .venv/bin/activate && python main.py --image "$(IMG)" --prompt "$(PROMPT)"

clean:
	rm -rf .venv output third_party/Wav2Lip checkpoints


