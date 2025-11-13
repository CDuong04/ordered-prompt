# ==== MultiNLI ordering sensitivity (0/1 label templating) ====
# This experiment probes ordering effects with few-shot prompts composed of
# two affinity buckets relative to the test example (different genre = 0,
# same genre = 1).

import random
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# ---------------------- Config ----------------------
# Choose your model: "llama3" or "qwen3"
MODEL_CHOICE = "qwen3"  # Change to "qwen3" to use Qwen instead

if MODEL_CHOICE == "llama3":
    model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
elif MODEL_CHOICE == "qwen3":
    model_id = "Qwen/Qwen2.5-7B-Instruct"  # or "Qwen/Qwen2-7B-Instruct" for Qwen2
else:
    raise ValueError(f"Unknown MODEL_CHOICE: {MODEL_CHOICE}")

shots_per_label = 15  # 15 from same genre + 15 from different genre = 30 total
label_values = (0, 1)  # 0 = different genre, 1 = same genre
k_examples = shots_per_label * len(label_values)
num_random_baseline_templates = 3
num_test_instances_to_run = 200
topk_logit_report = 5
print(
    f"[CFG] shots={k_examples} ({shots_per_label} per label) "
    f"random_templates={num_random_baseline_templates} tests_target={num_test_instances_to_run}"
)

# ---------------------- Load model and tokenizer ----------------------
print(f"[Load] Loading model: {model_id}")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto",
)
print(f"[Load] Model loaded on device: {model.device}")

device = model.device

# ---------------------- Load dataset ----------------------
print("[Load] MultiNLI dataset")
dataset_full = load_dataset("nyu-mll/multi_nli")

# MultiNLI has train_matched, train_mismatched, validation_matched, validation_mismatched
# We'll use train for demos and validation_matched for testing
demo_source_data = dataset_full["train"]
test_source_data = dataset_full["validation_matched"]

print(f"[Info] demos={len(demo_source_data)} tests={len(test_source_data)}")

# Extract vocabularies
all_genres = sorted(set(demo_source_data["genre"]) | set(test_source_data["genre"]))
# NLI labels: 0 = entailment, 1 = neutral, 2 = contradiction
nli_label_names = ["entailment", "neutral", "contradiction"]
print(f"[Vocab] Genres={len(all_genres)}: {all_genres}")
print(f"[Vocab] NLI labels: {nli_label_names}")

# ---------------------- Token map helpers ----------------------
def build_label_token_map(label_list, tokenizer):
    mapping = {}
    for label in label_list:
        with_space = tokenizer.encode(" " + label, add_special_tokens=False)
        no_space = tokenizer.encode(label, add_special_tokens=False)
        if with_space and len(with_space) == 1:
            mapping[label] = with_space[0]
        elif no_space and len(no_space) == 1:
            mapping[label] = no_space[0]
        elif with_space:
            mapping[label] = with_space[0]
        elif no_space:
            mapping[label] = no_space[0]
    return mapping


nli_token_map = build_label_token_map(nli_label_names, tokenizer)
print(f"[Tokenizable] NLI labels: {len(nli_token_map)}/{len(nli_label_names)}")


# ---------------------- Prompt & logits ----------------------
def format_nli_prompt(test_row, demos):
    """Format NLI prompt with demonstrations."""
    parts = []
    for demo in demos:
        parts.append(
            f"Premise: {demo['premise']}\n"
            f"Hypothesis: {demo['hypothesis']}\n"
            f"Relation: {nli_label_names[demo['label']]}"
        )
    parts.append(
        f"Premise: {test_row['premise']}\n"
        f"Hypothesis: {test_row['hypothesis']}\n"
        f"Relation:"
    )
    return "\n\n".join(parts).strip() + " "


@torch.no_grad()
def get_label_logits(prompt_str, label_token_map):
    if not label_token_map:
        return None
    inputs = tokenizer(prompt_str, return_tensors="pt").to(device)
    max_len = tokenizer.model_max_length
    if inputs["input_ids"].shape[1] >= max_len:
        original_len = inputs["input_ids"].shape[1]
        to_trunc = original_len - max_len + 5
        if to_trunc > 0:
            inputs["input_ids"] = inputs["input_ids"][:, to_trunc:]
            inputs["attention_mask"] = inputs["attention_mask"][:, to_trunc:]
    outputs = model(**inputs)
    last = outputs.logits[0, -1, :]
    return {label: last[token].item() for label, token in label_token_map.items()}


def predict_from_logits(label_logits):
    ordered = sorted(label_logits.items(), key=lambda item: item[1], reverse=True)
    return ordered[0][0], ordered


# ---------------------- Demo sampling helpers ----------------------
def prepare_demo_lookup(dataset):
    """Prepare lookups by genre for 2-level hierarchy."""
    by_genre = defaultdict(list)
    all_rows = []

    for idx in range(len(dataset)):
        row = dataset[idx]
        entry = {
            "premise": row["premise"],
            "hypothesis": row["hypothesis"],
            "label": row["label"],
            "genre": row["genre"],
            "_dataset_index": idx,
        }
        by_genre[entry["genre"]].append(entry)
        all_rows.append(entry)

    # Build cache for different-genre examples
    label0_cache = {}
    for genre in by_genre:
        others = []
        for other_genre, rows in by_genre.items():
            if other_genre != genre:
                others.extend(rows)
        label0_cache[genre] = others

    return by_genre, label0_cache


def sample_labelled_demos(test_row, by_genre, label0_cache, samples_per_label):
    """Sample demos with 2-level affinity: same genre (1) vs different genre (0)."""
    test_genre = test_row["genre"]

    # Label 1: same genre as test
    label1_pool = by_genre.get(test_genre, [])
    # Label 0: different genre from test
    label0_pool = label0_cache.get(test_genre, [])

    pools = {1: label1_pool, 0: label0_pool}
    for label, pool in pools.items():
        if len(pool) < samples_per_label:
            return None
    return {label: random.sample(pool, samples_per_label) for label, pool in pools.items()}


def instantiate_order(label_sequence, labelled_samples):
    counters = {label: 0 for label in label_values}
    ordered = []
    for label in label_sequence:
        idx = counters[label]
        ordered.append(labelled_samples[label][idx])
        counters[label] += 1
    return ordered


def build_ordering_templates(shots_per_label: int, num_random: int) -> List[Tuple[str, Tuple[int, ...]]]:
    """Build ordering templates for 2-level hierarchy (0 and 1 only)."""
    total_shots = shots_per_label * len(label_values)
    templates: List[Tuple[str, Tuple[int, ...]]] = []

    def add_template(name: str, seq: List[int]):
        if len(seq) != total_shots:
            raise ValueError(f"Template '{name}' has len={len(seq)}, expected {total_shots}")
        counts = {label: seq.count(label) for label in label_values}
        expected = {label: shots_per_label for label in label_values}
        if counts != expected:
            raise ValueError(f"Template '{name}' counts {counts}, expected {expected}")
        templates.append((name, tuple(seq)))

    # Basic orderings
    add_template("sorted_ascending", [0] * shots_per_label + [1] * shots_per_label)
    add_template("sorted_descending", [1] * shots_per_label + [0] * shots_per_label)
    add_template(
        "interleaved_01",
        [value for _ in range(shots_per_label) for value in (0, 1)],
    )
    add_template(
        "interleaved_10",
        [value for _ in range(shots_per_label) for value in (1, 0)],
    )

    # Advanced patterns
    half = shots_per_label // 2
    add_template(
        "sandwich_zeros",
        [0] * half + [1] * shots_per_label + [0] * (shots_per_label - half),
    )
    add_template(
        "sandwich_ones",
        [1] * half + [0] * shots_per_label + [1] * (shots_per_label - half),
    )

    # Block patterns
    quarter = shots_per_label // 4
    add_template(
        "ones_edges",
        [1] * quarter + [0] * shots_per_label + [1] * (shots_per_label - quarter),
    )
    add_template(
        "zeros_edges",
        [0] * quarter + [1] * shots_per_label + [0] * (shots_per_label - quarter),
    )

    # Random baselines
    base = [0] * shots_per_label + [1] * shots_per_label
    for ridx in range(1, num_random + 1):
        seq = base[:]
        random.shuffle(seq)
        add_template(f"random_baseline_{ridx}", seq)

    return templates


# ---------------------- Prepare caches ----------------------
by_genre, label0_cache = prepare_demo_lookup(demo_source_data)
random.seed(42)
ordering_templates = build_ordering_templates(shots_per_label, num_random_baseline_templates)
print(f"[Templates] Using {len(ordering_templates)} orderings: {[name for name, _ in ordering_templates]}")
for template_name, label_sequence in ordering_templates:
    seq_preview = "".join(str(label) for label in label_sequence)
    print(f"  {template_name}: {seq_preview}")
random_templates = [
    (name, "".join(str(label) for label in sequence))
    for name, sequence in ordering_templates
    if name.startswith("random_baseline_")
]
if random_templates:
    print("[Templates] Random baseline permutations:")
    for template_name, seq_preview in random_templates:
        print(f"  {template_name}: {seq_preview}")

candidate_indices = list(range(len(test_source_data)))
random.shuffle(candidate_indices)
sampled_demos_by_test: Dict[int, Dict[int, List[Dict]]] = {}
test_row_cache: Dict[int, Dict] = {}
skipped_due_to_pool = 0

for idx in candidate_indices:
    if len(sampled_demos_by_test) >= num_test_instances_to_run:
        break
    raw_row = test_source_data[idx]
    test_row = {
        "premise": raw_row["premise"],
        "hypothesis": raw_row["hypothesis"],
        "label": raw_row["label"],
        "genre": raw_row["genre"],
    }
    sampled = sample_labelled_demos(test_row, by_genre, label0_cache, shots_per_label)
    if sampled is None:
        skipped_due_to_pool += 1
        continue
    sampled_demos_by_test[idx] = sampled
    test_row_cache[idx] = test_row

selected_test_indices = list(sampled_demos_by_test.keys())
print(
    f"[Select] Prepared {len(selected_test_indices)} test rows "
    f"(skipped {skipped_due_to_pool} lacking {shots_per_label}-per-bucket demos)"
)

if not selected_test_indices:
    raise RuntimeError(f"No test instances satisfy the {shots_per_label}-per-label sampling requirement.")

# ---------------------- Experiment ----------------------
overall_results = []

print(
    f"\n==== RUNNING EXPERIMENT: tests={len(selected_test_indices)} "
    f"shots={k_examples} orderings={len(ordering_templates)} ===="
)
printed_prompt_templates = set()

# Progress bar for test instances
test_pbar = tqdm(
    selected_test_indices,
    desc=f"Processing NLI tests",
    unit="test"
)

for test_idx in test_pbar:
    test_row = test_row_cache[test_idx]
    gold_label_idx = test_row["label"]
    gold_label_name = nli_label_names[gold_label_idx]
    labelled_shots = sampled_demos_by_test[test_idx]

    order_results = []

    # Progress bar for orderings (nested)
    for order_name, label_sequence in tqdm(
        ordering_templates,
        desc=f"  Orderings",
        leave=False,
        unit="order"
    ):
        ordered_demos = instantiate_order(label_sequence, labelled_shots)
        prompt = format_nli_prompt(test_row, ordered_demos)
        logits = get_label_logits(prompt, nli_token_map)
        if logits is None:
            continue
        if order_name not in printed_prompt_templates:
            seq_preview = "".join(str(label) for label in label_sequence)
            tqdm.write(f"[Prompt Template][NLI] {order_name}: {seq_preview}")
            printed_prompt_templates.add(order_name)
        prediction, sorted_logits = predict_from_logits(logits)
        label_names = list(logits.keys())
        logit_tensor = torch.tensor([logits[label] for label in label_names], dtype=torch.float32)
        log_probs = torch.log_softmax(logit_tensor, dim=0)
        gold_loss = None
        if gold_label_name in logits:
            gold_idx = label_names.index(gold_label_name)
            gold_loss = float(-log_probs[gold_idx])
        else:
            tqdm.write(
                f"[Warn] Gold label '{gold_label_name}' missing from logits for template '{order_name}' "
                f"test_idx={test_idx}"
            )
        order_results.append(
            {
                "name": order_name,
                "label_sequence": list(label_sequence),
                "prediction": prediction,
                "correct": prediction == gold_label_name,
                "gold": gold_label_name,
                "logits_topk": sorted_logits[:topk_logit_report],
                "cross_entropy": gold_loss,
                "order_trace": [
                    {
                        "affinity_label": label_sequence[pos],
                        "genre": ordered_demos[pos]["genre"],
                        "nli_label": nli_label_names[ordered_demos[pos]["label"]],
                    }
                    for pos in range(k_examples)
                ],
            }
        )

    overall_results.append(
        {
            "test_index": int(test_idx),
            "test_genre": test_row["genre"],
            "gold": gold_label_name,
            "orders": order_results,
        }
    )
print(f"[Done] NLI on {len(selected_test_indices)} tests.")


# ---------------------- Summaries ----------------------
def summarize(results, ordering_templates):
    if not results:
        print(f"No results to summarize.")
        return

    template_names = [name for name, _ in ordering_templates]
    template_stats = {
        name: {"correct": 0, "total": 0, "loss_sum": 0.0, "loss_count": 0}
        for name in template_names
    }
    sensitive_instances = 0
    total_orders = 0
    total_correct = 0
    total_loss_sum = 0.0
    total_loss_count = 0

    for test_result in results:
        preds = set()
        for order in test_result["orders"]:
            name = order["name"]
            template_stats[name]["total"] += 1
            total_orders += 1
            if order["correct"]:
                template_stats[name]["correct"] += 1
                total_correct += 1
            loss = order.get("cross_entropy")
            if loss is not None:
                template_stats[name]["loss_sum"] += loss
                template_stats[name]["loss_count"] += 1
                total_loss_sum += loss
                total_loss_count += 1
            preds.add(order["prediction"])
        if len(preds) > 1:
            sensitive_instances += 1

    print(f"\n=== Summary: MultiNLI ===")
    print(f"Orders evaluated: {total_orders}")
    if total_orders:
        print(f"Aggregate accuracy: {total_correct / total_orders:.2%} ({total_correct}/{total_orders})")
    if total_loss_count:
        print(
            f"Aggregate cross-entropy: {total_loss_sum / total_loss_count:.4f} "
            f"(n={total_loss_count})"
        )
    print(
        f"Sensitive test instances (order changes prediction): "
        f"{sensitive_instances}/{len(results)}"
    )
    print("Per-template accuracy:")
    for name in template_names:
        stats = template_stats[name]
        if stats["total"] == 0:
            print(f"  {name}: n/a")
            continue
        acc = stats["correct"] / stats["total"]
        if stats["loss_count"]:
            avg_loss = stats["loss_sum"] / stats["loss_count"]
            print(
                f"  {name}: {acc:.2%} ({stats['correct']}/{stats['total']}) | "
                f"xent={avg_loss:.4f} (n={stats['loss_count']})"
            )
        else:
            print(f"  {name}: {acc:.2%} ({stats['correct']}/{stats['total']}) | xent=n/a")


summarize(overall_results, ordering_templates)
print("\n[Finished] MultiNLI ordering experiment.")
