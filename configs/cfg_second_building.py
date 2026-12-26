_base_ = "./base_config.py"

model = dict(classname_path="cls_second_building.txt", candidate_threshold=0.30)

dataset = dict(
    name="second",
    category="building",
    split="test",
    data_root="datasets/SECOND/derived/omni_test",
    image_a="im1",
    image_b="im2",
    label_dir="building_label_cvt",
    size=512,
    expected_pairs=1694,
    label_encoding="binary01",
    label_protocol="SECOND_OR",
    expected_gt=53276305,
)
