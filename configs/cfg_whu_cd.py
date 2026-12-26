_base_ = "./base_config.py"

model = dict(classname_path="cls_whu_cd.txt", candidate_threshold=0.40)

dataset = dict(
    name="whu",
    category="building",
    split="test",
    data_root="datasets/WHU-CD-512/test",
    image_a="A",
    image_b="B",
    label_dir="label",
    size=512,
    expected_pairs=660,
    label_encoding="binary",
    label_protocol="BCD",
    expected_gt=6387724,
)
