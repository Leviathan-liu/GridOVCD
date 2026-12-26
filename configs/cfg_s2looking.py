_base_ = "./base_config.py"

model = dict(classname_path="cls_s2looking.txt", candidate_threshold=0.55)

dataset = dict(
    name="s2looking",
    category="building",
    split="test",
    data_root="datasets/S2Looking/test",
    image_a="Image1",
    image_b="Image2",
    label_dir="label",
    size=1024,
    expected_pairs=1000,
    label_encoding="binary",
    label_protocol="BCD",
)
