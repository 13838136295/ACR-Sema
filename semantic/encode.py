"""Export category indices and description vectors for the POI catalog."""

import argparse
import json
import os

import numpy as np
import torch

ATTR_KEYS = ["main", "sub", "style", "func", "price", "time"]
FIELD_OF_ATTR = {"main": "main_cat", "sub": "sub_cat", "style": "style",
                 "func": "function", "price": "price_tier", "time": "time_pattern"}
UNK = "unknown"


def load_annotations(path):
    annotations = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            annotations[obj["category"]] = obj
    return annotations


def build_vocabs(annotations):
    """Build one vocabulary per attribute, with index zero reserved for unknown values."""
    vocabs = {}
    for attr in ATTR_KEYS:
        field = FIELD_OF_ATTR[attr]
        values = sorted({str(obj.get(field, "")).strip()
                         for obj in annotations.values()
                         if str(obj.get(field, "")).strip()})
        vocabs[attr] = [UNK] + values
    return vocabs


def attr_id(vocab, value):
    value = str(value).strip() if value is not None else ""
    if not value:
        return 0
    if value.lower() in ("n/a", "na", "n.a.", "none", "null", "-"):
        return 0
    try:
        return vocab.index(value)
    except ValueError:
        return 0


def encode_descriptions(descriptions, model_path, device_pref="auto"):
    """Read the last layer at the final retained token of each description."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    llm = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        device_map=device_pref,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        output_hidden_states=True,
    )
    llm.eval()
    device = next(llm.parameters()).device
    d_llm = llm.config.hidden_size
    print("[信息] LLM 隐状态维度 d_llm = {}".format(d_llm))

    vectors = {}
    descriptions = sorted(set(descriptions))
    for i, desc in enumerate(descriptions):
        inputs = tokenizer(desc, return_tensors="pt", truncation=True,
                           max_length=512).to(device)
        with torch.no_grad():
            outputs = llm(**inputs, output_hidden_states=True, return_dict=True)
        h = outputs.hidden_states[-1][0, -1, :].float().cpu().numpy().astype(np.float16)
        vectors[desc] = h
        if (i + 1) % 20 == 0 or (i + 1) == len(descriptions):
            print("[进度] 文本编码 {}/{}".format(i + 1, len(descriptions)))
    return vectors, d_llm


def main():
    parser = argparse.ArgumentParser(description="语义特征导出（属性 id + 文本隐状态）")
    parser.add_argument("--dataset", default="NYC", choices=["NYC", "TKY", "CA", "YELP"])
    parser.add_argument("--mode", default="llm", choices=["llm", "rule", "random"])
    parser.add_argument("--mapping", default=None)
    parser.add_argument("--annotation", default=None, help="标注 JSONL 路径")
    parser.add_argument("--model-path", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--d-llm", type=int, default=3584, help="LLM 隐状态维度（random 模式使用）")
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--out", default=None, help="输出 npz 路径")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    sem_dir = os.path.join(here, "语义数据", args.dataset)
    mapping_path = args.mapping or os.path.join(sem_dir, "poi类别映射.json")
    if args.annotation:
        ann_path = args.annotation
    elif args.mode == "llm":
        ann_path = os.path.join(sem_dir, "llm语义标注.jsonl")
    else:
        ann_path = os.path.join(sem_dir, "规则语义标注.jsonl")
    tag = {"llm": "llm", "rule": "rule", "random": "random"}[args.mode]
    out_path = args.out or os.path.join(sem_dir, "lasf语义特征_{}.npz".format(tag))
    vocab_path = os.path.join(os.path.dirname(out_path),
                              os.path.basename(out_path).replace(".npz", "_属性词表.json"))

    with open(mapping_path, "r", encoding="utf-8") as f:
        poi_mapping = json.load(f)
    num_pois = len(poi_mapping)
    poi_categories = [poi_mapping.get(str(i), "Unknown") for i in range(num_pois)]
    print("[信息] POI 数量: {}".format(num_pois))

    rng = np.random.RandomState(args.seed)

    if args.mode == "random":
        vocab_sizes = {"main": 12, "sub": 40, "style": 8, "func": 12, "price": 6, "time": 7}
        vocabs = {a: [UNK] + ["{}_{}".format(a, k) for k in range(1, n)]
                  for a, n in vocab_sizes.items()}
        attr_ids = {a: rng.randint(1, n, size=num_pois).astype(np.int64)
                    for a, n in vocab_sizes.items()}
        text_hidden = rng.randn(num_pois, args.d_llm).astype(np.float16) * 0.1
        text_mask = np.ones(num_pois, dtype=np.float32)
        d_llm = args.d_llm
    else:
        annotations = load_annotations(ann_path)
        print("[信息] 标注类别数: {}".format(len(annotations)))
        vocabs = build_vocabs(annotations)

        attr_ids = {a: np.zeros(num_pois, dtype=np.int64) for a in ATTR_KEYS}
        for poi_idx, cat in enumerate(poi_categories):
            obj = annotations.get(cat)
            if obj is None:
                continue
            for a in ATTR_KEYS:
                attr_ids[a][poi_idx] = attr_id(vocabs[a], obj.get(FIELD_OF_ATTR[a], ""))

        text_mask = np.zeros(num_pois, dtype=np.float32)
        if args.mode == "llm":
            desc_of_poi = []
            for cat in poi_categories:
                obj = annotations.get(cat)
                desc = str(obj.get("description", "")).strip() if obj else ""
                desc_of_poi.append(desc)
            uniq_descs = sorted({d for d in desc_of_poi if d})
            if not uniq_descs:
                raise RuntimeError("标注文件中没有可用 description，无法导出 LLM 文本特征")
            desc_vectors, d_llm = encode_descriptions(uniq_descs, args.model_path)
            text_hidden = np.zeros((num_pois, d_llm), dtype=np.float16)
            for poi_idx, desc in enumerate(desc_of_poi):
                if desc:
                    text_hidden[poi_idx] = desc_vectors[desc]
                    text_mask[poi_idx] = 1.0
        else:
            d_llm = args.d_llm
            text_hidden = np.zeros((num_pois, d_llm), dtype=np.float16)

    for a in ATTR_KEYS:
        cover = float((attr_ids[a] > 0).mean())
        print("[统计] 属性 {:5s} 词表大小 {:4d}，POI 覆盖率 {:.1f}%".format(
            a, len(vocabs[a]), 100.0 * cover))
    print("[统计] 文本覆盖率 {:.1f}%".format(100.0 * float(text_mask.mean())))

    np.savez_compressed(
        out_path,
        attr_main=attr_ids["main"], attr_sub=attr_ids["sub"],
        attr_style=attr_ids["style"], attr_func=attr_ids["func"],
        attr_price=attr_ids["price"], attr_time=attr_ids["time"],
        text_hidden=text_hidden, text_mask=text_mask,
    )
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocabs, f, ensure_ascii=False, indent=1)
    print("[输出] 特征文件: {}".format(out_path))
    print("[输出] 属性词表: {}".format(vocab_path))


if __name__ == "__main__":
    main()
