# ==== DBPEDIA template-based ordering experiment (L2/L3) ====
# Tests different orderings of L1-matching (1) vs non-matching (0) examples.
# k=20 shots: 10 with same L1, 10 with different L1.
# Templates tested: all 1s at start/end, interleaved, clustered, and random.

import math, random, itertools, numpy as np
from datasets import load_dataset, concatenate_datasets
import torch

# ---------------------- Config ----------------------
model_id = "meta-llama/Meta-Llama-3-8B-Instruct"  # informational
# Using local hierarchical JSONL files
train_file = "data/dbpedia/train_hierarchical.jsonl"
test_file = "data/dbpedia/test_hierarchical.jsonl"
demo_source_split_name = "train"
test_source_split_name = "test"

k_examples = 20
num_test_instances_to_run = 200
print(f"[CFG] shots={k_examples} tests={num_test_instances_to_run}")

# ---------------------- Load model and tokenizer ----------------------
from transformers import AutoModelForCausalLM, AutoTokenizer

# Use a smaller model for testing (change to model_id for production)
test_model_id = "gpt2"  # Using gpt2 for faster testing
print(f"[Load] Loading model: {test_model_id}")
tokenizer = AutoTokenizer.from_pretrained(test_model_id)
model = AutoModelForCausalLM.from_pretrained(test_model_id, torch_dtype=torch.float16, device_map="auto")
print(f"[Load] Model loaded on device: {model.device}")

device = model.device

# ---------------------- Load dataset ----------------------
print("[Load] DBPEDIA hierarchical dataset")
dataset_full = load_dataset(
    "json",
    data_files={
        "train": train_file,
        "test": test_file
    }
)

available_splits = list(dataset_full.keys())
if demo_source_split_name not in dataset_full or test_source_split_name not in dataset_full:
    only_split = available_splits[0]
    print(f"[Split] Re-splitting '{only_split}' 80/20 into train/test")
    tmp = dataset_full[only_split].train_test_split(test_size=0.2, seed=42)
    dataset_full = {"train": tmp["train"], "test": tmp["test"]}

demo_source_data = dataset_full[demo_source_split_name]
test_source_data = dataset_full[test_source_split_name]

need_cols = {"text", "l1", "l2", "l3"}
have_cols = set(demo_source_data.features.keys())
if not need_cols.issubset(have_cols):
    raise ValueError(f"Dataset must contain columns {need_cols}, got {have_cols}")

print(f"[Info] demos={len(demo_source_data)} tests={len(test_source_data)}")

full_for_vocab = concatenate_datasets([demo_source_data, test_source_data])
all_l1 = sorted(set(full_for_vocab["l1"]))
all_l2 = sorted(set(full_for_vocab["l2"]))
all_l3 = sorted(set(full_for_vocab["l3"]))
print(f"[Vocab] L1={len(all_l1)} L2={len(all_l2)} L3={len(all_l3)}")

# ---------------------- Token map helpers ----------------------
def build_label_token_map(label_list, tokenizer):
    m = {}
    for s in label_list:
        with_space = tokenizer.encode(" " + s, add_special_tokens=False)
        no_space  = tokenizer.encode(s, add_special_tokens=False)
        if with_space and len(with_space) == 1:
            m[s] = with_space[0]
        elif no_space and len(no_space) == 1:
            m[s] = no_space[0]
        elif with_space:
            m[s] = with_space[0]
        elif no_space:
            m[s] = no_space[0]
    return m

l2_token_map = build_label_token_map(all_l2, tokenizer)
l3_token_map = build_label_token_map(all_l3, tokenizer)
print(f"[Tokenizable] L2: {len(l2_token_map)}/{len(all_l2)} | L3: {len(l3_token_map)}/{len(all_l3)}")

# ---------------------- Prompting & logits ----------------------
def format_dbpedia_prompt(test_row, demos, target_level):
    assert target_level in ("l2", "l3")
    q_label = "Level 2" if target_level == "l2" else "Level 3"

    parts = []
    for d in demos:
        parts.append(
            f"Text: {d['text']}\n"
            f"Level 1: {d['l1']}\n"
            f"Question: What is the {q_label} category?\n"
            f"Answer: {d[target_level]}"
        )
    parts.append(
        f"Text: {test_row['text']}\n"
        f"Level 1: {test_row['l1']}\n"
        f"Question: What is the {q_label} category?\n"
        f"Answer:"
    )
    return "\n\n".join(parts).strip() + " "

@torch.no_grad()
def get_label_logits(prompt_str, label_token_map):
    if not label_token_map:
        return None
    inputs = tokenizer(prompt_str, return_tensors="pt").to(device)
    max_len = tokenizer.model_max_length
    if inputs['input_ids'].shape[1] >= max_len:
        original_len = inputs['input_ids'].shape[1]
        to_trunc = original_len - max_len + 5
        if to_trunc > 0:
            inputs['input_ids'] = inputs['input_ids'][:, to_trunc:]
            inputs['attention_mask'] = inputs['attention_mask'][:, to_trunc:]
    outputs = model(**inputs)
    last = outputs.logits[0, -1, :]
    return {lbl: last[tok].item() for lbl, tok in label_token_map.items()}


def predict_from_logits(label_logits):
    items = sorted(label_logits.items(), key=lambda t: t[1], reverse=True)
    return items[0][0], items

# ---------------------- Experiment ----------------------
random.seed(42)
targets = [("l2", l2_token_map, all_l2), ("l3", l3_token_map, all_l3)]
selected_test_indices = random.sample(
    range(len(test_source_data)),
    min(num_test_instances_to_run, len(test_source_data))
)

# ---------------------- Template-based demo selection ----------------------
def choose_demos_by_l1_match(test_row, pool, k):
    """
    Select k demos where k/2 have the same l1 as test_row (labeled '1')
    and k/2 have different l1 (labeled '0').
    Returns: (demos_list, labels_list) where labels are '1' or '0'
    """
    half_k = k // 2
    test_l1 = test_row["l1"]

    # Find matching and non-matching demos
    matching = [d for d in pool if d["l1"] == test_l1]
    non_matching = [d for d in pool if d["l1"] != test_l1]

    if len(matching) < half_k:
        raise ValueError(f"Not enough matching demos. Need {half_k}, have {len(matching)}")
    if len(non_matching) < half_k:
        raise ValueError(f"Not enough non-matching demos. Need {half_k}, have {len(non_matching)}")

    # Sample half_k from each group
    selected_matching = random.sample(matching, half_k)
    selected_non_matching = random.sample(non_matching, half_k)

    # Create demos list with labels
    demos = []
    labels = []
    for d in selected_matching:
        demos.append(d)
        labels.append('1')
    for d in selected_non_matching:
        demos.append(d)
        labels.append('0')

    return demos, labels

# ---------------------- Create templates ----------------------
def generate_random_template(k, num_ones):
    """Generate a random template with num_ones 1s and (k-num_ones) 0s"""
    template = ['1'] * num_ones + ['0'] * (k - num_ones)
    random.shuffle(template)
    return ''.join(template)

# Define templates
k_half = k_examples // 2
templates = []

# 1. All 1s at the beginning
templates.append(('1' * k_half + '0' * k_half, "All 1s at beginning"))

# 2. All 1s at the end
templates.append(('0' * k_half + '1' * k_half, "All 1s at end"))

# 3. Interleaved: 1010101010...
templates.append(('10' * k_half, "Interleaved 10"))

# 4. Interleaved: 0101010101...
templates.append(('01' * k_half, "Interleaved 01"))

# 5. Clustered: groups of 5
if k_examples >= 10:
    templates.append(('11111' * (k_half // 5) + '00000' * (k_half // 5), "Clustered (groups of 5)"))

# 6-10. Random templates
num_random = 5
print("\n[Templates] Generating random templates:")
for i in range(num_random):
    random.seed(42 + i)  # Different seed for each random template
    rand_template = generate_random_template(k_examples, k_half)
    templates.append((rand_template, f"Random-{i+1}"))
    print(f"  Random-{i+1}: {rand_template}")

print(f"\n[Templates] Total templates to test: {len(templates)}")
for temp, name in templates:
    print(f"  {name}: {temp}")

# ---------------------- Run experiment ----------------------
overall_results = {"l2": {}, "l3": {}}

print(f"\n==== RUNNING EXPERIMENT: tests={len(selected_test_indices)} shots={k_examples} templates={len(templates)} ====")
for target_level, token_map, label_vocab in targets:
    print(f"\n-- Target: {target_level.upper()} --")

    # Initialize results for each template
    for template_str, template_name in templates:
        overall_results[target_level][template_name] = []

    for run_idx, test_i in enumerate(selected_test_indices, 1):
        test_row = test_source_data[test_i]
        gold = test_row[target_level]

        # Select demos once per test instance
        demos, demo_labels = choose_demos_by_l1_match(test_row, demo_source_data, k_examples)

        if run_idx <= 3:  # Print first few for debugging
            print(f"  [Test {run_idx}] l1={test_row['l1']}, gold={gold}, demo_labels={''.join(demo_labels)}")

        # Test each template on this test instance
        for template_str, template_name in templates:
            # Reorder demos according to template
            # Template defines the order of 1s and 0s
            ordered_demos = []
            ones_idx = 0
            zeros_idx = k_half

            for char in template_str:
                if char == '1':
                    # Find next demo with label '1'
                    while ones_idx < len(demos) and demo_labels[ones_idx] != '1':
                        ones_idx += 1
                    if ones_idx < len(demos):
                        ordered_demos.append(demos[ones_idx])
                        ones_idx += 1
                else:  # char == '0'
                    # Find next demo with label '0'
                    while zeros_idx < len(demos) and demo_labels[zeros_idx] != '0':
                        zeros_idx += 1
                    if zeros_idx < len(demos):
                        ordered_demos.append(demos[zeros_idx])
                        zeros_idx += 1

            prompt = format_dbpedia_prompt(test_row, ordered_demos, target_level)
            logits = get_label_logits(prompt, token_map)
            if not logits:
                continue
            pred, sorted_logits = predict_from_logits(logits)

            overall_results[target_level][template_name].append({
                "test_index": int(test_i),
                "test_l1": test_row["l1"],
                "gold": gold,
                "prediction": pred,
                "correct": pred == gold,
                "template": template_str,
            })

        if run_idx % 10 == 0:
            print(f"  Progress: {run_idx}/{len(selected_test_indices)} tests completed")

    print(f"[Done] {target_level.upper()} on {len(selected_test_indices)} tests.")

# ---------------------- Summaries and Plotting ----------------------
def summarize_and_plot(results_for_level, level_name):
    """
    results_for_level is a dict: {template_name: [list of result dicts]}
    """
    print(f"\n=== Summary: {level_name.upper()} ===")

    template_accuracies = {}
    for template_name, results in results_for_level.items():
        if not results:
            template_accuracies[template_name] = 0.0
            continue
        correct = sum(1 for r in results if r["correct"])
        total = len(results)
        acc = correct / total if total > 0 else 0.0
        template_accuracies[template_name] = acc
        print(f"  {template_name:25s}: {acc:.2%} ({correct}/{total})")

    return template_accuracies

# Summarize results
l2_accuracies = summarize_and_plot(overall_results["l2"], "l2")
l3_accuracies = summarize_and_plot(overall_results["l3"], "l3")

# ---------------------- Plotting ----------------------
import matplotlib.pyplot as plt

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# L2 plot
template_names = list(l2_accuracies.keys())
accuracies_l2 = [l2_accuracies[name] * 100 for name in template_names]

ax1.barh(template_names, accuracies_l2, color='steelblue')
ax1.set_xlabel('Accuracy (%)', fontsize=12)
ax1.set_title('L2 Accuracy by Template', fontsize=14, fontweight='bold')
ax1.set_xlim(0, 100)
ax1.grid(axis='x', alpha=0.3)

# Add value labels on bars
for i, v in enumerate(accuracies_l2):
    ax1.text(v + 1, i, f'{v:.1f}%', va='center', fontsize=9)

# L3 plot
accuracies_l3 = [l3_accuracies[name] * 100 for name in template_names]

ax2.barh(template_names, accuracies_l3, color='coral')
ax2.set_xlabel('Accuracy (%)', fontsize=12)
ax2.set_title('L3 Accuracy by Template', fontsize=14, fontweight='bold')
ax2.set_xlim(0, 100)
ax2.grid(axis='x', alpha=0.3)

# Add value labels on bars
for i, v in enumerate(accuracies_l3):
    ax2.text(v + 1, i, f'{v:.1f}%', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('template_accuracies.png', dpi=300, bbox_inches='tight')
print(f"\n[Plot] Saved template accuracies plot to: template_accuracies.png")

# Also create a comparison plot
fig2, ax = plt.subplots(figsize=(12, 8))

x = np.arange(len(template_names))
width = 0.35

bars1 = ax.bar(x - width/2, accuracies_l2, width, label='L2', color='steelblue')
bars2 = ax.bar(x + width/2, accuracies_l3, width, label='L3', color='coral')

ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Template Accuracy Comparison: L2 vs L3', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(template_names, rotation=45, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 100)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('template_comparison.png', dpi=300, bbox_inches='tight')
print(f"[Plot] Saved comparison plot to: template_comparison.png")

print("\n[Finished] DBPEDIA template ordering experiment.")