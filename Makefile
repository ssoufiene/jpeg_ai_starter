check:
	python scripts/check_install.py

check_strict:
	python scripts/check_install.py --strict

install_cpu:
	bash ubuntu/install_cpu.sh

install_gpu:
	bash ubuntu/install_gpu.sh

example:
	./jpegai make-example

cellpose_smoke:
	./jpegai eval examples/cellpose/test --image-glob "*_img.png" --rates 12 25 50 --out results/cellpose_smoke --overwrite

eval_example:
	./jpegai eval examples/dataset/test --image-glob "*.png" --rates 12 25 50 --out results/example --overwrite

clean_results:
	rm -rf results/*

download_models:
	bash ubuntu/download_official_models.sh

package_models:
	python scripts/package_official_models.py --models-dir models --output dist/jpeg_ai_official_models.tar.gz

package_training_models:
	python scripts/package_official_models.py --models-dir models --model-dirs VM_common/train_stages/MSE_VariableRate_12 --output dist/jpeg_ai_training_checkpoints.tar.gz
