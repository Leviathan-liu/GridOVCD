_base_ = "./base_config.py"

model = dict(classname_path="cls_levir_cd.txt", candidate_threshold=0.60)

dataset = dict(
    name="levir",
    category="building",
    split="test",
    data_root="datasets/LEVIR-CD/omni_layout/test",
    image_a="A",
    image_b="B",
    label_dir="label",
    size=1024,
    expected_pairs=128,
    label_encoding="levir",
    label_protocol="BCD",
    expected_gt=6837404,
)
