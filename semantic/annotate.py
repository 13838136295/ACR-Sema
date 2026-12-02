"""Annotate each distinct category with six attributes and a description."""

import argparse
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SYSTEM_PROMPT = (
    "You are a POI attribute classifier. Based on the POI's original category, "
    "output the classification JSON.\n"
    "Output format:\n"
    '{"main_cat":"X","sub_cat":"X","style":"X","function":"X","price_tier":"X",'
    '"time_pattern":"X","description":"X"}\n'
    "Field descriptions:\n"
    "  - main_cat: Main category\n"
    "  - sub_cat: Sub-category\n"
    "  - style: Style\n"
    "  - function: Function\n"
    "  - price_tier: Price level\n"
    "  - time_pattern: Time pattern\n"
    "  - description: One concise English sentence"
)

REQUIRED_FIELDS = ["main_cat", "sub_cat", "style", "function", "price_tier",
                   "time_pattern", "description"]


def build_user_prompt(category):
    return 'POI original category: "' + category + '"'


def parse_annotation(text):
    """Read the first complete JSON object and check its seven fields."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    result = {}
    for field in REQUIRED_FIELDS:
        value = obj.get(field, None)
        if value is None:
            return None
        result[field] = str(value).strip()
    if not result["description"]:
        return None
    return result


def annotate_category(llm, tokenizer, category, device, max_new_tokens=128, max_retries=2):
    """Annotate one category and retry malformed JSON with corrective feedback."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(category)},
    ]
    for attempt in range(max_retries + 1):
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False,
                                                    add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = llm.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        parsed = parse_annotation(gen_text)
        if parsed is not None:
            return parsed
        messages.append({"role": "assistant", "content": gen_text[:200]})
        messages.append({"role": "user", "content":
                         "Your reply is not a valid JSON. Output ONLY the JSON object with all seven fields."})
    return None


def main():
    parser = argparse.ArgumentParser(description="LLM 离线语义标注（六属性 + 描述）")
    parser.add_argument("--dataset", default="NYC", choices=["NYC", "TKY", "CA", "YELP"])
    parser.add_argument("--mapping", default=None, help="poi类别映射.json，默认 语义数据/{DS}/poi类别映射.json")
    parser.add_argument("--model-path", default="Qwen/Qwen2.5-7B-Instruct",
                        help="本地 HF 模型路径或 Hub 模型名（论文使用 Qwen2.5-7B-Instruct）")
    parser.add_argument("--out", default=None, help="输出 JSONL 路径")
    parser.add_argument("--force", action="store_true",
                        help="忽略已有标注并按当前 Prompt 重新生成全部类别")
    parser.add_argument("--max-new-tokens", type=int, default=128,
                        help="生成最大 token 数（实测 description 仅约 50-60 token，128 足够且省显存）")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    mapping_path = args.mapping or os.path.join(here, "语义数据", args.dataset, "poi类别映射.json")
    out_path = args.out or os.path.join(here, "语义数据", args.dataset, "llm语义标注.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(mapping_path, "r", encoding="utf-8") as f:
        poi_mapping = json.load(f)
    categories = sorted({cat for cat in poi_mapping.values() if cat and cat != "Unknown"})
    print("[信息] 待标注唯一类别数: {}".format(len(categories)))

    done = {}
    if os.path.exists(out_path) and not args.force:
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                parsed = {k: obj.get(k, "") for k in REQUIRED_FIELDS}
                if all(k in obj for k in REQUIRED_FIELDS):
                    done[obj["category"]] = parsed
        print("[信息] 已完成标注类别数: {}".format(len(done)))

    todo = [c for c in categories if c not in done]
    if not todo:
        print("[信息] 全部类别已标注，无需调用模型。")
        return

    print("[信息] 加载模型: {}（4-bit 量化）".format(args.model_path))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    llm = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    llm.eval()
    device = next(llm.parameters()).device
    print("[信息] 模型加载完成，设备: {}".format(device))

    n_ok, n_fail = 0, 0
    t_start = time.time()
    file_mode = "w" if args.force else "a"
    with open(out_path, file_mode, encoding="utf-8") as fout:
        for i, category in enumerate(todo):
            parsed = annotate_category(llm, tokenizer, category, device,
                                       max_new_tokens=args.max_new_tokens)
            if parsed is None:
                n_fail += 1
                print("[警告] 标注失败（已跳过，稍后重跑即可续跑）: {}".format(category))
                continue
            record = {"category": category}
            record.update(parsed)
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()
            done[category] = parsed
            n_ok += 1
            if (i + 1) % 10 == 0 or (i + 1) == len(todo):
                speed = (i + 1) / max(1e-6, time.time() - t_start)
                print("[进度] {}/{} 成功，失败 {}，速度 {:.2f} 类/秒".format(
                    i + 1, len(todo), n_fail, speed))

    print("[完成] 新增成功 {} 类，失败 {} 类；输出文件: {}".format(n_ok, n_fail, out_path))
    if n_fail > 0:
        print("[提示] 失败类别可重新运行本脚本自动续跑。")


if __name__ == "__main__":
    main()
