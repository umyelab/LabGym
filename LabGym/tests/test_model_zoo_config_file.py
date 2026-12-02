"""Regression: model-zoo config paths without pkg_resources."""

import os

import pytest

from LabGym.detectron2 import model_zoo


def test_get_config_file_resolves_existing_config():
	config_path = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
	file_path = model_zoo.get_config_file(config_path)

	assert isinstance(file_path, str)
	assert os.path.isfile(file_path)
	assert file_path.endswith(os.path.join("configs", config_path.replace("/", os.sep)))


def test_get_config_file_rejects_missing_config():
	with pytest.raises(RuntimeError, match="not available in Model Zoo"):
		model_zoo.get_config_file("Does-Not-Exist/nope.yaml")
